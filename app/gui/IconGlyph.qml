import QtQuick 2.15

// One icon of Windows' icon font, by its code point. macOS does not have that font: there the
// matching SF Symbol is drawn in its place (backend/macnative.mm, symbolFor — a code point used
// for the first time has to be added to it).
Item {
    id: icon
    property string glyph: ""
    property int size: 16
    property color color: "white"

    readonly property bool _mac: Qt.platform.os === "osx"
    // Windows 11 names it Segoe Fluent Icons, Windows 10 Segoe MDL2 Assets — same code points.
    readonly property string _family: _mac ? "" : Qt.fontFamilies().indexOf("Segoe Fluent Icons") >= 0
                                                  ? "Segoe Fluent Icons" : "Segoe MDL2 Assets"

    implicitWidth: _mac ? size : text.implicitWidth
    implicitHeight: _mac ? size : text.implicitHeight

    Text {
        id: text
        visible: !icon._mac
        text: icon._mac ? "" : icon.glyph
        font.family: icon._mac ? Qt.application.font.family : icon._family
        font.pixelSize: icon.size
        color: icon.color
    }
    Image {
        visible: icon._mac
        anchors.fill: parent
        sourceSize.width: icon.size * Screen.devicePixelRatio
        sourceSize.height: icon.size * Screen.devicePixelRatio
        source: icon._mac && icon.glyph.length > 0
                ? "image://symbols/" + icon.glyph.charCodeAt(0).toString(16) + "/" + icon.color.toString().slice(1) : ""
    }
}
