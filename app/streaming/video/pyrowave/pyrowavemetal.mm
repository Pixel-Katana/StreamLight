// PyroWaveDecoder for macOS, StreamLight's own. pyrowavedecoder.cpp needs Vulkan, which macOS does
// not have; this one runs the codec's two steps as Metal compute (shaders/pyrowave_decode.metal) and
// hands out CVPixelBuffers like VideoToolbox's, so the renderers show them as any other codec's.
//
// NB: this project is built without ARC.

// Avoids the clash between AVFoundation's and libavutil's AVMediaType, as in vt_metal.mm
#define AVMediaType AVMediaType_FFmpeg
#include "pyrowavedecoder.h"
extern "C" {
#include <libavutil/hwcontext.h>
}
#undef AVMediaType

#include "path.h"
#include "SDL_compat.h"

#include <QString>

#include <chrono>
#include <cstring>

#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

namespace {

constexpr int k_Levels = 5;
constexpr int k_Components = 3;
constexpr int k_Bands = 4;
constexpr size_t k_HeaderWords = 2;

// Mirrors DequantArgs in the shader
struct DequantArgs {
    uint32_t blockOffset;
    uint32_t blockStride;
    uint32_t slice;
    uint32_t payloadBytes;
};

int alignedSize(int size)
{
    constexpr int alignment = 1 << k_Levels;
    return std::max((size + alignment - 1) & ~(alignment - 1), 4 << k_Levels);
}

uint64_t nowUs()
{
    return std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
}

}

struct PyroWaveDecoder::Impl {
    Config config;
    PyroWaveFraming::StreamGeometry geometry {};
    PyroWaveFraming::Frame parsed;

    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> dequant = nil;
    id<MTLComputePipelineState> luma[2] = {};       // the next LL, the picture
    id<MTLComputePipelineState> chroma[2] = {};

    // The four bands of each level; slice 0, LL, also as a texture of its own to write into
    id<MTLTexture> bands[k_Components][k_Levels] = {};
    id<MTLTexture> lowBand[k_Components][k_Levels] = {};

    uint32_t blockCount = 0;
    uint32_t blockOffset[k_Components][k_Levels][k_Bands] = {};

    // decode() waits for the GPU, so one of each is enough
    id<MTLBuffer> offsets = nil;
    id<MTLBuffer> payload = nil;

    CVMetalTextureCacheRef textureCache = nullptr;
    CVPixelBufferPoolRef pools[2] = {};             // limited range, full range
    AVBufferRef* hwDevice = nullptr;
    AVBufferRef* hwFrames = nullptr;

    ~Impl()
    {
        for (int c = 0; c < k_Components; c++) {
            for (int l = 0; l < k_Levels; l++) {
                [lowBand[c][l] release];
                [bands[c][l] release];
            }
        }
        [offsets release];
        [payload release];
        [dequant release];
        for (int i = 0; i < 2; i++) {
            [luma[i] release];
            [chroma[i] release];
            CVPixelBufferPoolRelease(pools[i]);
        }
        if (textureCache != nullptr) {
            CFRelease(textureCache);
        }
        [queue release];
        [device release];
        av_buffer_unref(&hwFrames);
        av_buffer_unref(&hwDevice);
    }

    // 4:2:0 chroma has no level 0: its picture comes out of level 1
    bool hasLevel(int component, int level) const
    {
        return level > 0 || component == 0 || config.chroma444;
    }

    id<MTLComputePipelineState> pipeline(id<MTLLibrary> library, NSString* name, bool final)
    {
        MTLFunctionConstantValues* values = [[[MTLFunctionConstantValues alloc] init] autorelease];
        const bool tenBit = config.tenBit;
        [values setConstantValue:&final type:MTLDataTypeBool atIndex:0];
        [values setConstantValue:&tenBit type:MTLDataTypeBool atIndex:1];
        NSError* error = nil;
        id<MTLFunction> function = [[library newFunctionWithName:name constantValues:values error:&error] autorelease];
        id<MTLComputePipelineState> state = function == nil ? nil :
                [device newComputePipelineStateWithFunction:function error:&error];
        if (state == nil) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "PyroWave: cannot build %s: %s",
                         name.UTF8String, error.localizedDescription.UTF8String);
        }
        return state;
    }

    bool createPipelines()
    {
        NSString* source = QString::fromUtf8(Path::readDataFile("pyrowave_decode.metal")).toNSString();
        NSError* error = nil;
        id<MTLLibrary> library = [[device newLibraryWithSource:source options:nil error:&error] autorelease];
        if (library == nil) {
            SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "PyroWave: cannot compile the shaders: %s",
                         error.localizedDescription.UTF8String);
            return false;
        }
        dequant = pipeline(library, @"pyrowave_dequant", false);
        for (int i = 0; i < 2; i++) {
            luma[i] = pipeline(library, @"pyrowave_idwt_luma", i == 1);
            chroma[i] = pipeline(library, @"pyrowave_idwt_chroma", i == 1);
            if (luma[i] == nil || chroma[i] == nil || luma[i].maxTotalThreadsPerThreadgroup < 40
                    || chroma[i].maxTotalThreadsPerThreadgroup < 40) {
                return false;
            }
        }
        // The sign bits are counted across whole SIMD groups that fill the threadgroup
        return dequant != nil && dequant.maxTotalThreadsPerThreadgroup >= 128
                && 128 % dequant.threadExecutionWidth == 0;
    }

    bool createBands()
    {
        const int width = alignedSize(config.width);
        const int height = alignedSize(config.height);
        // The order of the blocks in the stream: coarsest level first
        for (int level = k_Levels - 1; level >= 0; level--) {
            const int w = width >> (level + 1);
            const int h = height >> (level + 1);
            for (int c = 0; c < k_Components; c++) {
                if (!hasLevel(c, level)) {
                    continue;
                }
                MTLTextureDescriptor* desc = [[[MTLTextureDescriptor alloc] init] autorelease];
                desc.textureType = MTLTextureType2DArray;
                // Half floats for the two large levels, as in the codec's own decoder. In 10 bits they
                // would cost up to a step or so of accuracy.
                desc.pixelFormat = level < 2 && !config.tenBit ? MTLPixelFormatR16Float : MTLPixelFormatR32Float;
                desc.width = w;
                desc.height = h;
                desc.arrayLength = k_Bands;
                desc.storageMode = MTLStorageModePrivate;
                desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                bands[c][level] = [device newTextureWithDescriptor:desc];
                lowBand[c][level] = [bands[c][level] newTextureViewWithPixelFormat:desc.pixelFormat
                                                                       textureType:MTLTextureType2D
                                                                            levels:NSMakeRange(0, 1)
                                                                            slices:NSMakeRange(0, 1)];
                if (lowBand[c][level] == nil) {
                    return false;
                }
                for (int band = level == k_Levels - 1 ? 0 : 1; band < k_Bands; band++) {
                    blockOffset[c][level][band] = blockCount;
                    blockCount += ((w + 31) / 32) * ((h + 31) / 32);
                }
            }
        }
        offsets = [device newBufferWithLength:blockCount * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        return offsets != nil;
    }

    bool createOutput()
    {
        const OSType formats[2][2][2] = {
            { { kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange },
              { kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_420YpCbCr10BiPlanarFullRange } },
            { { kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange, kCVPixelFormatType_444YpCbCr8BiPlanarFullRange },
              { kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange, kCVPixelFormatType_444YpCbCr10BiPlanarFullRange } },
        };
        for (int full = 0; full < 2; full++) {
            NSDictionary* attributes = @{
                (id)kCVPixelBufferPixelFormatTypeKey: @(formats[config.chroma444][config.tenBit][full]),
                (id)kCVPixelBufferWidthKey: @(config.width),
                (id)kCVPixelBufferHeightKey: @(config.height),
                (id)kCVPixelBufferIOSurfacePropertiesKey: @{},
                (id)kCVPixelBufferMetalCompatibilityKey: @YES,
            };
            if (CVPixelBufferPoolCreate(kCFAllocatorDefault, nullptr, (CFDictionaryRef)attributes,
                                        &pools[full]) != kCVReturnSuccess) {
                return false;
            }
        }

        NSDictionary* usage = @{ (id)kCVMetalTextureUsage: @(MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite) };
        if (CVMetalTextureCacheCreate(kCFAllocatorDefault, nullptr, device, (CFDictionaryRef)usage,
                                      &textureCache) != kCVReturnSuccess) {
            return false;
        }

        // Only describes the frames to the renderers, which ask it for their depth and layout
        if (av_hwdevice_ctx_create(&hwDevice, AV_HWDEVICE_TYPE_VIDEOTOOLBOX, nullptr, nullptr, 0) < 0) {
            return false;
        }
        hwFrames = av_hwframe_ctx_alloc(hwDevice);
        if (hwFrames == nullptr) {
            return false;
        }
        auto frames = reinterpret_cast<AVHWFramesContext*>(hwFrames->data);
        frames->format = AV_PIX_FMT_VIDEOTOOLBOX;
        frames->sw_format = config.chroma444 ? (config.tenBit ? AV_PIX_FMT_P410 : AV_PIX_FMT_NV24)
                                             : (config.tenBit ? AV_PIX_FMT_P010 : AV_PIX_FMT_NV12);
        frames->width = config.width;
        frames->height = config.height;
        return av_hwframe_ctx_init(hwFrames) >= 0;
    }

    // Copies the frame's records to the GPU and notes where each block went. Their sizes and
    // indices were validated by PyroWaveFraming::parse(); they are checked again since the shader
    // relies on them.
    bool upload(const uint8_t* data, uint32_t& blocks, uint32_t& payloadBytes, std::string& error)
    {
        size_t total = 0;
        for (const auto& span : parsed.spans) {
            total += span.size;
        }
        if (payload == nil || payload.length < total) {
            [payload release];
            payload = [device newBufferWithLength:std::max<size_t>(total * 2, 1024 * 1024)
                                          options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
            if (payload == nil) {
                error = "out of memory";
                return false;
            }
        }

        auto offset = static_cast<uint32_t*>(offsets.contents);
        auto words = static_cast<uint8_t*>(payload.contents);
        memset(offset, 0xff, blockCount * sizeof(uint32_t));
        size_t used = 0;
        blocks = 0;
        for (const auto& span : parsed.spans) {
            size_t at = 0;
            while (span.size - at >= k_HeaderWords * 4) {
                uint32_t header[k_HeaderWords];
                memcpy(header, data + span.offset + at, sizeof(header));
                if (header[0] >> 31) {
                    at += sizeof(header);           // the sequence header
                    continue;
                }
                const size_t size = ((header[0] >> 16) & 0xfff) * 4;
                const uint32_t index = header[1] >> 8;
                if (size < sizeof(header) || size > span.size - at || index >= blockCount) {
                    error = "malformed block record";
                    return false;
                }
                if (offset[index] == UINT32_MAX) {
                    offset[index] = uint32_t(used / 4);
                    memcpy(words + used, data + span.offset + at, size);
                    used += size;
                    blocks++;
                }
                at += size;
            }
        }
        payloadBytes = uint32_t(used);
        return true;
    }

    void encode(id<MTLCommandBuffer> commands, id<MTLTexture> lumaOut, id<MTLTexture> chromaOut, uint32_t payloadBytes)
    {
        // Everything between two barriers may run at once
        id<MTLComputeCommandEncoder> encoder =
                [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        [encoder setComputePipelineState:dequant];
        [encoder setBuffer:offsets offset:0 atIndex:0];
        [encoder setBuffer:payload offset:0 atIndex:1];
        [encoder setThreadgroupMemoryLength:16 * sizeof(uint32_t) atIndex:0];
        [encoder setThreadgroupMemoryLength:128 * sizeof(uint32_t) atIndex:1];
        for (int level = 0; level < k_Levels; level++) {
            for (int c = 0; c < k_Components; c++) {
                if (!hasLevel(c, level)) {
                    continue;
                }
                id<MTLTexture> texture = bands[c][level];
                const MTLSize groups = MTLSizeMake((texture.width + 31) / 32, (texture.height + 31) / 32, 1);
                [encoder setTexture:texture atIndex:0];
                for (int band = level == k_Levels - 1 ? 0 : 1; band < k_Bands; band++) {
                    const DequantArgs args = { blockOffset[c][level][band], uint32_t(groups.width), uint32_t(band), payloadBytes };
                    [encoder setBytes:&args length:sizeof(args) atIndex:2];
                    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
        }

        for (int level = k_Levels - 1; level >= 0; level--) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeTextures];
            const MTLSize threads = MTLSizeMake(40, 1, 1);

            id<MTLTexture> out = level == 0 ? lumaOut : lowBand[0][level - 1];
            [encoder setComputePipelineState:luma[level == 0]];
            [encoder setTexture:bands[0][level] atIndex:0];
            [encoder setTexture:out atIndex:2];
            [encoder setThreadgroupMemoryLength:40 * 32 * sizeof(float) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((out.width + 31) / 32, (out.height + 31) / 32, 1)
                    threadsPerThreadgroup:threads];

            if (!hasLevel(1, level)) {
                continue;
            }
            const bool final = !hasLevel(1, level - 1) || level == 0;
            out = final ? chromaOut : lowBand[1][level - 1];
            [encoder setComputePipelineState:chroma[final]];
            [encoder setTexture:bands[1][level] atIndex:0];
            [encoder setTexture:bands[2][level] atIndex:1];
            [encoder setTexture:out atIndex:2];
            [encoder setTexture:final ? nil : lowBand[2][level - 1] atIndex:3];
            [encoder setThreadgroupMemoryLength:40 * 32 * 2 * sizeof(float) atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake((out.width + 31) / 32, (out.height + 31) / 32, 1)
                    threadsPerThreadgroup:threads];
        }
        [encoder endEncoding];
    }

    CVMetalTextureRef mapPlane(CVPixelBufferRef buffer, int plane)
    {
        const MTLPixelFormat format = config.tenBit ? (plane == 0 ? MTLPixelFormatR16Unorm : MTLPixelFormatRG16Unorm)
                                                    : (plane == 0 ? MTLPixelFormatR8Unorm : MTLPixelFormatRG8Unorm);
        CVMetalTextureRef texture = nullptr;
        CVMetalTextureCacheCreateTextureFromImage(kCFAllocatorDefault, textureCache, buffer, nullptr, format,
                                                  CVPixelBufferGetWidthOfPlane(buffer, plane),
                                                  CVPixelBufferGetHeightOfPlane(buffer, plane), plane, &texture);
        return texture;
    }
};

PyroWaveDecoder::PyroWaveDecoder() = default;
PyroWaveDecoder::~PyroWaveDecoder() = default;

bool PyroWaveDecoder::hasAsynchronousOutput() const
{
    return false;
}

bool PyroWaveDecoder::initialize(const Config& config, IPyroWaveSurfacePool*)
{ @autoreleasepool {
    if (config.width <= 0 || config.height <= 0 || config.width > 16384 || config.height > 16384
            || (!config.chroma444 && ((config.width | config.height) & 1))) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "PyroWave: unsupported size %dx%d", config.width, config.height);
        return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->config = config;
    impl->geometry = { config.width, config.height, config.chroma444 };
    impl->device = MTLCreateSystemDefaultDevice();
    impl->queue = [impl->device newCommandQueue];
    if (impl->queue == nil || !impl->createPipelines() || !impl->createBands() || !impl->createOutput()) {
        SDL_LogError(SDL_LOG_CATEGORY_APPLICATION, "PyroWave: this Mac's GPU cannot decode it");
        return false;
    }

    SDL_LogInfo(SDL_LOG_CATEGORY_APPLICATION, "PyroWave decoder ready: %dx%d %s %d-bit, Metal on %s",
                config.width, config.height, config.chroma444 ? "4:4:4" : "4:2:0", config.tenBit ? 10 : 8,
                impl->device.name.UTF8String);
    m_Impl = std::move(impl);
    return true;
}}

bool PyroWaveDecoder::decode(const uint8_t* data, size_t size,
                             const std::vector<PyroWaveFraming::Segment>& packets, size_t criticalPackets,
                             AVFrame* frame, DecodeDiagnostics* diagnostics)
{ @autoreleasepool {
    Impl& impl = *m_Impl;
    uint64_t phaseStart = nowUs();
    const auto phaseDone = [&](int phase) {
        const uint64_t now = nowUs();
        if (diagnostics != nullptr) {
            diagnostics->phaseUs[phase] = now - phaseStart;
        }
        phaseStart = now;
    };
    if (diagnostics != nullptr) {
        *diagnostics = {};
    }

    m_LastFramePartial = false;
    if (!PyroWaveFraming::parse(data, size, packets, criticalPackets, impl.geometry, impl.parsed, m_LastError)) {
        return false;
    }
    m_LastFraming = impl.parsed.framing;
    phaseDone(0);

    uint32_t blocks = 0, payloadBytes = 0;
    if (!impl.upload(data, blocks, payloadBytes, m_LastError)) {
        return false;
    }
    if (diagnostics != nullptr) {
        diagnostics->payloadBytes = payloadBytes;
        diagnostics->receivedBlocks = impl.parsed.blockRecords;
        diagnostics->announcedBlocks = impl.parsed.announcedBlocks;
        diagnostics->paddingBytes = impl.parsed.paddingBytes;
        diagnostics->partial = impl.parsed.partial;
    }

    // The same conditions as pyrowavedecoder.cpp
    if (!impl.parsed.partial) {
        if (blocks < (impl.parsed.sequenceHeaderSeen ? impl.parsed.announcedBlocks : impl.blockCount)) {
            m_LastError = "frame is incomplete";
            return false;
        }
    }
    else if (!impl.parsed.coarseLevelIntact) {
        m_LastError = "part of the coarsest wavelet level was lost";
        return false;
    }
    else if (blocks == 0) {
        m_LastError = "no decodable blocks arrived";
        return false;
    }
    m_LastFramePartial = impl.parsed.partial;
    phaseDone(1);

    CVPixelBufferRef buffer = nullptr;
    if (CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, impl.pools[impl.config.fullRange], &buffer) != kCVReturnSuccess) {
        m_LastError = "no output picture";
        return false;
    }
    CVMetalTextureRef lumaPlane = impl.mapPlane(buffer, 0);
    CVMetalTextureRef chromaPlane = impl.mapPlane(buffer, 1);
    phaseDone(2);

    bool ok = false;
    if (lumaPlane != nullptr && chromaPlane != nullptr) {
        id<MTLCommandBuffer> commands = [impl.queue commandBuffer];
        impl.encode(commands, CVMetalTextureGetTexture(lumaPlane), CVMetalTextureGetTexture(chromaPlane), payloadBytes);
        [commands commit];
        phaseDone(3);
        // The renderer reads the picture on a queue of its own, which knows nothing of this one
        [commands waitUntilCompleted];
        phaseDone(4);
        ok = commands.status == MTLCommandBufferStatusCompleted;
        m_LastError = ok ? std::string() : std::string("GPU decode failed: ") + (commands.error.localizedDescription.UTF8String ?: "unknown");
    }
    else {
        m_LastError = "cannot map the output picture";
    }
    if (lumaPlane != nullptr) {
        CFRelease(lumaPlane);
    }
    if (chromaPlane != nullptr) {
        CFRelease(chromaPlane);
    }

    if (ok) {
        frame->buf[0] = av_buffer_create(reinterpret_cast<uint8_t*>(buffer), sizeof(buffer),
                                         [](void*, uint8_t* data) { CVPixelBufferRelease(reinterpret_cast<CVPixelBufferRef>(data)); },
                                         nullptr, 0);
        frame->hw_frames_ctx = av_buffer_ref(impl.hwFrames);
    }
    if (!ok || frame->buf[0] == nullptr) {
        CVPixelBufferRelease(buffer);
        return false;
    }
    frame->data[3] = reinterpret_cast<uint8_t*>(buffer);
    frame->format = AV_PIX_FMT_VIDEOTOOLBOX;
    frame->width = impl.config.width;
    frame->height = impl.config.height;
    // Hosts average each 2x2 quad for 4:2:0 chroma
    frame->chroma_location = AVCHROMA_LOC_CENTER;
    frame->flags |= AV_FRAME_FLAG_KEY;
    return true;
}}
