import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Dialog {
    id: dialogRoot

    property string message: ""
    property string cancelText: "Cancel"
    property string confirmText: "Delete"
    property bool destructive: true

    modal: true
    anchors.centerIn: Overlay.overlay
    width: 380
    bottomPadding: 14
    closePolicy: Popup.CloseOnEscape | Popup.CloseOnPressOutsideParent

    background: Rectangle {
        objectName: "confirmDialogBackground"
        color: "#FFFFFF"
        border.color: "#D1D5DB"
        border.width: 1
        radius: 8
    }

    header: Label {
        objectName: "confirmDialogHeader"
        text: dialogRoot.title
        color: "#111827"
        font.pixelSize: 15
        font.weight: Font.DemiBold
        leftPadding: 16
        rightPadding: 16
        topPadding: 14
        bottomPadding: 8
    }

    contentItem: Label {
        objectName: "confirmDialogContent"
        width: 340
        leftPadding: 16
        rightPadding: 16
        topPadding: 4
        bottomPadding: 8
        text: dialogRoot.message
        color: "#1F2937"
        font.pixelSize: 13
        wrapMode: Text.Wrap
    }

    footer: RowLayout {
        spacing: 8

        Item { Layout.fillWidth: true }

        Button {
            objectName: "confirmCancelButton"
            text: dialogRoot.cancelText
            padding: 8
            onClicked: dialogRoot.reject()
            background: Rectangle {
                radius: 6
                color: parent.hovered ? "#D1D5DB" : "#E5E7EB"
            }
            contentItem: Text {
                text: parent.text
                color: "#1F2937"
                font.pixelSize: 12
                font.weight: Font.Medium
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
        }

        Button {
            objectName: "confirmAcceptButton"
            text: dialogRoot.confirmText
            padding: 8
            onClicked: dialogRoot.accept()
            background: Rectangle {
                radius: 6
                color: dialogRoot.destructive
                    ? (parent.hovered ? "#B91C1C" : "#DC2626")
                    : (parent.hovered ? "#1D4ED8" : "#2563EB")
            }
            contentItem: Text {
                text: parent.text
                color: "#FFFFFF"
                font.pixelSize: 12
                font.weight: Font.Medium
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
            }
        }

        Item { width: 12 }
    }
}
