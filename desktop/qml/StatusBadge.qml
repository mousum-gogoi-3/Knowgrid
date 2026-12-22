import QtQuick
import QtQuick.Controls

Rectangle {
    id: root

    property string text: ""
    property color badgeColor: "#E5E7EB"
    property color textColor: "#1F2937"

    radius: 10
    color: badgeColor
    implicitHeight: label.implicitHeight + 8
    implicitWidth: label.implicitWidth + 18

    Accessible.role: Accessible.Indicator
    Accessible.name: root.text

    Label {
        id: label
        anchors.centerIn: parent
        text: root.text
        color: root.textColor
        font.pixelSize: 12
        font.weight: Font.Medium
    }
}
