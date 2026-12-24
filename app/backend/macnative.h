#pragma once

#include <QByteArray>
#include <QHostAddress>
#include <QString>
#include <QtGlobal>

#include <functional>
#include <string>

class QQuickImageProvider;

/**
 * What the app asks of macOS itself. The Windows side of each of these lives in the file that uses
 * it, behind Q_OS_WIN32; here they are together because they need Objective-C.
 */
namespace MacNative
{
    struct Battery
    {
        bool present = false;
        int percent = -1;
        bool pluggedIn = false;
        bool charging = false;
    };
    Battery battery();

    /** System Settings › Accessibility › Motion › Reduce motion. */
    bool reduceMotion();

    struct Interface
    {
        enum Kind { Unknown, Ethernet, WiFi, Virtual };
        Kind kind = Unknown;
        QString name;           // as System Settings shows it
        quint64 mbps = 0;       // 0 when it reports none
    };
    /** The interface that routes to @p host. Nothing is sent. */
    Interface interfaceForHost(const QHostAddress& host);

    /** Path of Tailscale.app, from either its own download or the App Store; empty without it. */
    QString tailscalePath();
    bool tailscaleRunning();
    /** Starts it without taking the focus. */
    bool launchTailscale(const QString& appPath);

    /** Called with false when the displays go to sleep, true when they wake. On the GUI thread. */
    void onScreensAwake(std::function<void(bool)> callback);

    /** A short sound with several voices, so that a repeat does not cut the previous one off. */
    class Sound
    {
    public:
        Sound(const QByteArray& wav, int voices);
        ~Sound();
        Sound(const Sound&) = delete;
        Sound& operator=(const Sound&) = delete;
        void setVolume(float volume);
        void play();
    private:
        void* m_Voices;         // NSArray<AVAudioPlayer*>*
        int m_Next = 0;
    };

    struct ClipboardText
    {
        enum Kind { Text, Empty, Own, NoText, TooLarge };
        Kind kind = NoText;
        std::string utf8;
        bool sensitive = false;
    };
    unsigned long clipboardSequence();
    ClipboardText readClipboard(size_t maxBytes);
    /** Returns the sequence number after the write, or 0 when it failed. */
    unsigned long writeClipboard(const QString& text, bool sensitive);
    void clearClipboard();

    /**
     * "image://symbols/<code point>/<colour>": the SF Symbol standing for an icon of Windows' icon
     * font, which macOS does not have. See IconGlyph.qml. The engine takes ownership.
     */
    QQuickImageProvider* createSymbolProvider();
}
