#include "macnative.h"

#include <QColor>
#include <QHash>
#include <QImage>
#include <QQuickImageProvider>
#include <QStringList>

#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#import <IOKit/ps/IOPowerSources.h>
#import <IOKit/ps/IOPSKeys.h>
#import <SystemConfiguration/SystemConfiguration.h>

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <net/route.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <vector>

// NB: this project is built without ARC.

namespace
{
    // Ours: marks what this app wrote on the host's behalf, so that it is not sent back.
    NSPasteboardType const k_OwnType = @"dev.foggybytes.ClipboardSync";

    // The password managers' markers (nspasteboard.org).
    NSPasteboardType const k_ConcealedType = @"org.nspasteboard.ConcealedType";
    NSPasteboardType const k_TransientType = @"org.nspasteboard.TransientType";
    NSPasteboardType const k_OnePasswordType = @"com.agilebits.onepassword";

    // The Mac App Store's Tailscale, and the one from tailscale.com.
    NSArray<NSString*>* tailscaleIds()
    {
        return @[ @"io.tailscale.ipn.macsys", @"io.tailscale.ipn.macos" ];
    }

    // The BSD name of the interface that carries traffic to the host: connecting a UDP socket
    // resolves the route and picks the source address without sending anything.
    QByteArray routeTo(const QHostAddress& host)
    {
        const bool v4 = host.protocol() == QAbstractSocket::IPv4Protocol;
        sockaddr_storage remote = {};
        socklen_t remoteLen;
        if (v4) {
            auto* sa = reinterpret_cast<sockaddr_in*>(&remote);
            sa->sin_len = sizeof(*sa);
            sa->sin_family = AF_INET;
            sa->sin_port = htons(9);
            sa->sin_addr.s_addr = htonl(host.toIPv4Address());
            remoteLen = sizeof(*sa);
        }
        else {
            auto* sa = reinterpret_cast<sockaddr_in6*>(&remote);
            sa->sin6_len = sizeof(*sa);
            sa->sin6_family = AF_INET6;
            sa->sin6_port = htons(9);
            const Q_IPV6ADDR a = host.toIPv6Address();
            memcpy(&sa->sin6_addr, &a, sizeof(a));
            if (!host.scopeId().isEmpty()) {
                sa->sin6_scope_id = if_nametoindex(host.scopeId().toUtf8().constData());
            }
            remoteLen = sizeof(*sa);
        }

        const int fd = socket(remote.ss_family, SOCK_DGRAM, 0);
        if (fd < 0) {
            return {};
        }
        sockaddr_storage local = {};
        socklen_t localLen = sizeof(local);
        const bool ok = connect(fd, reinterpret_cast<sockaddr*>(&remote), remoteLen) == 0
                && getsockname(fd, reinterpret_cast<sockaddr*>(&local), &localLen) == 0;
        close(fd);
        if (!ok) {
            return {};
        }

        ifaddrs* list = nullptr;
        if (getifaddrs(&list) != 0) {
            return {};
        }
        QByteArray name;
        for (const ifaddrs* i = list; i != nullptr && name.isEmpty(); i = i->ifa_next) {
            if (i->ifa_addr == nullptr || i->ifa_addr->sa_family != local.ss_family) {
                continue;
            }
            const bool same = v4
                    ? reinterpret_cast<const sockaddr_in*>(i->ifa_addr)->sin_addr.s_addr
                      == reinterpret_cast<const sockaddr_in*>(&local)->sin_addr.s_addr
                    : IN6_ARE_ADDR_EQUAL(&reinterpret_cast<const sockaddr_in6*>(i->ifa_addr)->sin6_addr,
                                         &reinterpret_cast<const sockaddr_in6*>(&local)->sin6_addr);
            if (same) {
                name = i->ifa_name;
            }
        }
        freeifaddrs(list);
        return name;
    }

    // NET_RT_IFLIST2, because the rate getifaddrs() gives is 32 bits: 10 Gbps does not fit.
    quint64 linkMbps(const QByteArray& bsdName)
    {
        const unsigned int index = if_nametoindex(bsdName.constData());
        int mib[] = { CTL_NET, PF_ROUTE, 0, 0, NET_RT_IFLIST2, int(index) };
        size_t len = 0;
        if (index == 0 || sysctl(mib, 6, nullptr, &len, nullptr, 0) != 0) {
            return 0;
        }
        std::vector<char> buf(len);
        if (sysctl(mib, 6, buf.data(), &len, nullptr, 0) != 0) {
            return 0;
        }
        for (size_t pos = 0; pos + sizeof(if_msghdr) <= len; ) {
            const auto* hdr = reinterpret_cast<const if_msghdr*>(buf.data() + pos);
            if (hdr->ifm_msglen == 0) {
                break;
            }
            if (hdr->ifm_type == RTM_IFINFO2 && hdr->ifm_index == index) {
                return reinterpret_cast<const if_msghdr2*>(hdr)->ifm_data.ifi_baudrate / 1000000ULL;
            }
            pos += hdr->ifm_msglen;
        }
        return 0;
    }

    NSString* symbolFor(uint codePoint)
    {
        switch (codePoint) {
        case 0xE701: return @"wifi";
        case 0xE706: return @"sun.max";
        case 0xE708: return @"moon";
        case 0xE70F: return @"pencil";
        case 0xE712: return @"ellipsis";
        case 0xE713: return @"gearshape";
        case 0xE714: return @"video";
        case 0xE72E: return @"lock";
        case 0xE74A: return @"arrow.up";
        case 0xE74D: return @"trash";
        case 0xE767: return @"speaker.wave.2";
        case 0xE7E8: return @"power";
        case 0xE81E: return @"square.3.layers.3d";
        case 0xE839: return @"cable.connector";
        case 0xE895: return @"arrow.triangle.2.circlepath";
        case 0xE945: return @"bolt";
        case 0xE946: return @"info.circle";
        case 0xE968: return @"network";
        case 0xE9D9: return @"waveform.path.ecg";
        case 0xEA18: return @"shield";
        case 0xEB9F: return @"photo";
        case 0xEC4A: return @"speedometer";
        default:     return @"questionmark";
        }
    }

    class SymbolProvider : public QQuickImageProvider
    {
    public:
        SymbolProvider() : QQuickImageProvider(QQuickImageProvider::Image) {}

        QImage requestImage(const QString& id, QSize* size, const QSize& requestedSize) override
        { @autoreleasepool {
            const QStringList parts = id.split(QLatin1Char('/'));
            const uint codePoint = parts.value(0).toUInt(nullptr, 16);
            const QColor colour(QLatin1Char('#') + parts.value(1));
            const int side = requestedSize.width() > 0 ? requestedSize.width() : 64;

            QImage image(side, side, QImage::Format_ARGB32_Premultiplied);
            image.fill(Qt::transparent);
            if (size != nullptr) {
                *size = image.size();
            }

            NSImage* symbol = [NSImage imageWithSystemSymbolName:symbolFor(codePoint) accessibilityDescription:nil];
            symbol = [symbol imageWithSymbolConfiguration:
                      [NSImageSymbolConfiguration configurationWithPointSize:side weight:NSFontWeightRegular]];
            if (symbol == nil || symbol.size.width <= 0 || symbol.size.height <= 0) {
                return image;
            }

            CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            CGContextRef cg = CGBitmapContextCreate(image.bits(), side, side, 8, image.bytesPerLine(), space,
                                                    (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Host);
            CGColorSpaceRelease(space);
            if (cg == nullptr) {
                return image;
            }

            // Fitted in the square, keeping its shape, then painted over in the colour asked for.
            const CGFloat scale = side / MAX(symbol.size.width, symbol.size.height);
            const NSSize fitted = NSMakeSize(symbol.size.width * scale, symbol.size.height * scale);
            const NSRect rect = NSMakeRect((side - fitted.width) / 2, (side - fitted.height) / 2, fitted.width, fitted.height);
            [NSGraphicsContext saveGraphicsState];
            [NSGraphicsContext setCurrentContext:[NSGraphicsContext graphicsContextWithCGContext:cg flipped:NO]];
            [symbol drawInRect:rect fromRect:NSZeroRect operation:NSCompositingOperationSourceOver fraction:1.0];
            [[NSColor colorWithSRGBRed:colour.redF() green:colour.greenF() blue:colour.blueF() alpha:colour.alphaF()] set];
            NSRectFillUsingOperation(NSMakeRect(0, 0, side, side), NSCompositingOperationSourceIn);
            [NSGraphicsContext restoreGraphicsState];
            CGContextRelease(cg);
            return image;
        }}
    };
}

MacNative::Battery MacNative::battery()
{
    Battery out;
    CFTypeRef info = IOPSCopyPowerSourcesInfo();
    if (info == nullptr) {
        return out;
    }
    CFArrayRef sources = IOPSCopyPowerSourcesList(info);
    for (CFIndex i = 0; sources != nullptr && i < CFArrayGetCount(sources); i++) {
        NSDictionary* d = (NSDictionary*)IOPSGetPowerSourceDescription(info, CFArrayGetValueAtIndex(sources, i));
        // The Mac's own battery only: a UPS is listed here too.
        if (![d[@kIOPSTypeKey] isEqual:@kIOPSInternalBatteryType] || ![d[@kIOPSIsPresentKey] boolValue]) {
            continue;
        }
        const int max = [d[@kIOPSMaxCapacityKey] intValue];
        if (max <= 0) {
            continue;
        }
        out.present = true;
        out.percent = qBound(0, qRound([d[@kIOPSCurrentCapacityKey] intValue] * 100.0 / max), 100);
        out.pluggedIn = [d[@kIOPSPowerSourceStateKey] isEqual:@kIOPSACPowerValue];
        out.charging = [d[@kIOPSIsChargingKey] boolValue];
        break;
    }
    if (sources != nullptr) {
        CFRelease(sources);
    }
    CFRelease(info);
    return out;
}

bool MacNative::reduceMotion()
{
    return NSWorkspace.sharedWorkspace.accessibilityDisplayShouldReduceMotion;
}

MacNative::Interface MacNative::interfaceForHost(const QHostAddress& host)
{ @autoreleasepool {
    Interface out;
    const QByteArray bsd = routeTo(host);
    if (bsd.isEmpty()) {
        return out;
    }

    // Only hardware is in this list by type: Tailscale and the other VPNs are utun interfaces,
    // which are not in it at all.
    out.kind = Interface::Virtual;
    out.name = QString::fromUtf8(bsd);
    NSArray* all = [(NSArray*)SCNetworkInterfaceCopyAll() autorelease];
    for (id item in all) {
        SCNetworkInterfaceRef i = (SCNetworkInterfaceRef)item;
        NSString* name = (NSString*)SCNetworkInterfaceGetBSDName(i);
        if (name == nil || bsd != name.UTF8String) {
            continue;
        }
        NSString* type = (NSString*)SCNetworkInterfaceGetInterfaceType(i);
        if ([type isEqualToString:(NSString*)kSCNetworkInterfaceTypeIEEE80211]) {
            out.kind = Interface::WiFi;
        }
        else if ([type isEqualToString:(NSString*)kSCNetworkInterfaceTypeEthernet]) {
            out.kind = Interface::Ethernet;
        }
        if (NSString* shown = (NSString*)SCNetworkInterfaceGetLocalizedDisplayName(i)) {
            out.name = QString::fromNSString(shown);
        }
        break;
    }
    out.mbps = linkMbps(bsd);
    return out;
}}

QString MacNative::tailscalePath()
{ @autoreleasepool {
    for (NSString* bundleId in tailscaleIds()) {
        if (NSURL* url = [NSWorkspace.sharedWorkspace URLForApplicationWithBundleIdentifier:bundleId]) {
            return QString::fromNSString(url.path);
        }
    }
    return {};
}}

bool MacNative::tailscaleRunning()
{ @autoreleasepool {
    for (NSString* bundleId in tailscaleIds()) {
        if ([NSRunningApplication runningApplicationsWithBundleIdentifier:bundleId].count > 0) {
            return true;
        }
    }
    return false;
}}

bool MacNative::launchTailscale(const QString& appPath)
{ @autoreleasepool {
    NSWorkspaceOpenConfiguration* config = [NSWorkspaceOpenConfiguration configuration];
    config.activates = NO;
    [NSWorkspace.sharedWorkspace openApplicationAtURL:[NSURL fileURLWithPath:appPath.toNSString()]
                                        configuration:config
                                    completionHandler:nil];
    return true;
}}

void MacNative::onScreensAwake(std::function<void(bool)> callback)
{
    // Never removed: the one listener lives as long as the app.
    NSNotificationCenter* center = NSWorkspace.sharedWorkspace.notificationCenter;
    [center addObserverForName:NSWorkspaceScreensDidSleepNotification object:nil queue:NSOperationQueue.mainQueue
                    usingBlock:^(NSNotification*) { callback(false); }];
    [center addObserverForName:NSWorkspaceScreensDidWakeNotification object:nil queue:NSOperationQueue.mainQueue
                    usingBlock:^(NSNotification*) { callback(true); }];
}

MacNative::Sound::Sound(const QByteArray& wav, int voices)
{ @autoreleasepool {
    NSMutableArray* players = [[NSMutableArray alloc] init];
    NSData* data = wav.toNSData();
    for (int i = 0; i < voices; i++) {
        AVAudioPlayer* player = [[AVAudioPlayer alloc] initWithData:data error:nil];
        if (player != nil) {
            [player prepareToPlay];
            [players addObject:player];
            [player release];
        }
    }
    m_Voices = players;
}}

MacNative::Sound::~Sound()
{ @autoreleasepool {
    NSMutableArray* players = (NSMutableArray*)m_Voices;
    for (AVAudioPlayer* player in players) {
        [player stop];
    }
    [players release];
}}

void MacNative::Sound::setVolume(float volume)
{
    for (AVAudioPlayer* player in (NSArray*)m_Voices) {
        player.volume = volume;
    }
}

void MacNative::Sound::play()
{ @autoreleasepool {
    NSArray* players = (NSArray*)m_Voices;
    if (players.count == 0) {
        return;
    }
    AVAudioPlayer* player = players[m_Next];
    m_Next = (m_Next + 1) % int(players.count);
    player.currentTime = 0;
    [player play];
}}

unsigned long MacNative::clipboardSequence()
{
    return (unsigned long)NSPasteboard.generalPasteboard.changeCount;
}

MacNative::ClipboardText MacNative::readClipboard(size_t maxBytes)
{ @autoreleasepool {
    ClipboardText out;
    NSPasteboard* board = NSPasteboard.generalPasteboard;
    NSArray<NSPasteboardType>* types = board.types;
    if (types.count == 0) {
        out.kind = ClipboardText::Empty;
        return out;
    }
    // Checked before the text is read: macOS may ask the user before letting an app read it.
    if ([types containsObject:k_OwnType]) {
        out.kind = ClipboardText::Own;
        return out;
    }
    if (![types containsObject:NSPasteboardTypeString]) {
        return out;
    }
    NSString* text = [board stringForType:NSPasteboardTypeString];
    if (text == nil) {
        return out;
    }
    const NSUInteger bytes = [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    if (text.length == 0) {
        out.kind = ClipboardText::Empty;
    }
    else if (bytes > maxBytes) {
        out.kind = ClipboardText::TooLarge;
    }
    else {
        out.kind = ClipboardText::Text;
        out.utf8.assign(text.UTF8String, bytes);
        out.sensitive = [types containsObject:k_ConcealedType] || [types containsObject:k_TransientType]
                || [types containsObject:k_OnePasswordType];
    }
    return out;
}}

unsigned long MacNative::writeClipboard(const QString& text, bool sensitive)
{ @autoreleasepool {
    QString lf = text;
    lf.replace(QStringLiteral("\r\n"), QStringLiteral("\n"));

    NSPasteboard* board = NSPasteboard.generalPasteboard;
    // A password stays on this Mac: not to the user's other devices through Universal Clipboard.
    [board prepareForNewContentsWithOptions:sensitive ? NSPasteboardContentsCurrentHostOnly : 0];
    if (![board setString:lf.toNSString() forType:NSPasteboardTypeString]) {
        return 0;
    }
    [board setData:[NSData data] forType:k_OwnType];
    if (sensitive) {
        [board setData:[NSData data] forType:k_ConcealedType];
        [board setData:[NSData data] forType:k_TransientType];
    }
    return (unsigned long)board.changeCount;
}}

void MacNative::clearClipboard()
{
    [NSPasteboard.generalPasteboard clearContents];
}

QQuickImageProvider* MacNative::createSymbolProvider()
{
    return new SymbolProvider;
}
