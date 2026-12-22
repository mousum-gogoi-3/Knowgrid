import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: window
    visible: true
    width: 1100
    height: 720
    minimumWidth: 860
    minimumHeight: 560
    title: "Knowgrid"
    color: "#F3F4F6"

    property int currentPage: 0

    onCurrentPageChanged: {
        if (currentPage === 2 && appBridge.connected) {
            appBridge.refreshLibrary()
        }
    }

    function dbBadgeText() {
        if (!appBridge.connected) {
            return "DB: Unavailable"
        }
        return appBridge.databaseReady ? "DB: Ready" : "DB: Unavailable"
    }

    function dbBadgeColor() {
        if (appBridge.connected && appBridge.databaseReady) {
            return "#DCFCE7"
        }
        return "#E5E7EB"
    }

    function dbBadgeTextColor() {
        if (appBridge.connected && appBridge.databaseReady) {
            return "#166534"
        }
        return "#4B5563"
    }

    function indexBadgeText() {
        if (!appBridge.connected || appBridge.indexStatus === "unavailable") {
            return "Index: Unavailable"
        }
        if (appBridge.indexStatus === "in_sync") {
            return "Index: In Sync"
        }
        if (appBridge.indexStatus === "out_of_sync") {
            return "Index: Out of Sync"
        }
        return "Index: —"
    }

    function indexBadgeColor() {
        if (!appBridge.connected || appBridge.indexStatus === "unavailable" || appBridge.indexStatus === "unknown") {
            return "#E5E7EB"
        }
        if (appBridge.indexStatus === "in_sync") {
            return "#DCFCE7"
        }
        return "#FEF3C7"
    }

    function indexBadgeTextColor() {
        if (!appBridge.connected || appBridge.indexStatus === "unavailable" || appBridge.indexStatus === "unknown") {
            return "#4B5563"
        }
        if (appBridge.indexStatus === "in_sync") {
            return "#166534"
        }
        return "#92400E"
    }

    function connectionLabel() {
        if (appBridge.backendState === "running") {
            return "Connected (127.0.0.1:" + appBridge.backendPort + ")"
        }
        if (appBridge.backendState === "starting") {
            return "Starting backend…"
        }
        if (appBridge.backendState === "restarting") {
            return "Restarting backend…"
        }
        if (appBridge.backendState === "error") {
            return "Backend Error"
        }
        return "Stopped"
    }

    function connectionDotColor() {
        if (appBridge.backendState === "running") {
            return "#16A34A"
        }
        if (appBridge.backendState === "starting" || appBridge.backendState === "restarting") {
            return "#D97706"
        }
        if (appBridge.backendState === "error") {
            return "#DC2626"
        }
        return "#6B7280"
    }

    function showBanner() {
        return appBridge.backendState === "starting"
            || appBridge.backendState === "restarting"
            || appBridge.backendState === "error"
            || appBridge.errorMessage !== ""
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Top status bar
        Rectangle {
            Layout.fillWidth: true
            height: 48
            color: "#FFFFFF"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 14

                Label {
                    text: "Knowgrid"
                    font.pixelSize: 18
                    font.weight: Font.Bold
                    color: "#111827"
                }

                Item { Layout.fillWidth: true }

                RowLayout {
                    spacing: 6
                    Accessible.role: Accessible.Indicator
                    Accessible.name: window.connectionLabel()

                    Rectangle {
                        width: 10
                        height: 10
                        radius: 5
                        color: window.connectionDotColor()
                    }

                    Label {
                        id: connectionStatusLabel
                        text: window.connectionLabel()
                        font.pixelSize: 13
                        color: "#1F2937"
                    }
                }

                StatusBadge {
                    id: dbStatusBadge
                    text: window.dbBadgeText()
                    badgeColor: window.dbBadgeColor()
                    textColor: window.dbBadgeTextColor()
                }

                StatusBadge {
                    id: indexStatusBadge
                    text: window.indexBadgeText()
                    badgeColor: window.indexBadgeColor()
                    textColor: window.indexBadgeTextColor()
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            height: 1
            color: "#D1D5DB"
        }

        // Notification banner (starting / restarting / error)
        Rectangle {
            id: notificationBanner
            visible: window.showBanner()
            Layout.fillWidth: true
            implicitHeight: bannerRow.implicitHeight + 14
            color: appBridge.backendState === "error" ? "#FEE2E2" : "#FEF3C7"

            RowLayout {
                id: bannerRow
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 10

                Label {
                    id: bannerText
                    Layout.fillWidth: true
                    text: appBridge.errorMessage !== "" ? appBridge.errorMessage : appBridge.statusMessage
                    color: appBridge.backendState === "error" ? "#991B1B" : "#92400E"
                    font.pixelSize: 13
                    wrapMode: Text.Wrap
                }

                Button {
                    text: "Restart Backend"
                    visible: appBridge.backendState === "error" || appBridge.backendState === "stopped"
                    onClicked: appBridge.restartBackend()
                    Accessible.name: "Restart Backend"
                    background: Rectangle { radius: 6; color: parent.hovered ? "#D1D5DB" : "#E5E7EB" }
                    contentItem: Text { text: parent.text; color: "#1F2937"; font: parent.font; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                }

                Button {
                    text: "Dismiss"
                    visible: appBridge.errorMessage !== ""
                    onClicked: appBridge.clearError()
                    Accessible.name: "Dismiss error banner"
                    background: Rectangle { radius: 6; color: parent.hovered ? "#D1D5DB" : "#E5E7EB" }
                    contentItem: Text { text: parent.text; color: "#1F2937"; font: parent.font; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                }
            }
        }

        // Main workspace: left navigation rail + StackLayout
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Left navigation rail
            Rectangle {
                Layout.fillHeight: true
                Layout.preferredWidth: 184
                color: "#FFFFFF"

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 10
                    spacing: 6

                    Button {
                        id: navAskButton
                        text: "Ask / RAG"
                        checkable: true
                        checked: window.currentPage === 0
                        Layout.fillWidth: true
                        onClicked: window.currentPage = 0
                        Accessible.name: "Navigate to Ask / RAG"
                        padding: 8
                        background: Rectangle {
                            radius: 6
                            color: parent.checked ? "#DBEAFE" : (parent.hovered ? "#E5E7EB" : "#F3F4F6")
                            border.color: parent.checked ? "#93C5FD" : "transparent"
                            border.width: 1
                        }
                        contentItem: Text {
                            text: parent.text
                            color: parent.checked ? "#1D4ED8" : "#1F2937"
                            font.pixelSize: 13
                            font.weight: parent.checked ? Font.DemiBold : Font.Normal
                            horizontalAlignment: Text.AlignLeft
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 6
                        }
                    }

                    Button {
                        id: navSearchButton
                        text: "Search"
                        checkable: true
                        checked: window.currentPage === 1
                        Layout.fillWidth: true
                        onClicked: window.currentPage = 1
                        Accessible.name: "Navigate to Search"
                        padding: 8
                        background: Rectangle {
                            radius: 6
                            color: parent.checked ? "#DBEAFE" : (parent.hovered ? "#E5E7EB" : "#F3F4F6")
                            border.color: parent.checked ? "#93C5FD" : "transparent"
                            border.width: 1
                        }
                        contentItem: Text {
                            text: parent.text
                            color: parent.checked ? "#1D4ED8" : "#1F2937"
                            font.pixelSize: 13
                            font.weight: parent.checked ? Font.DemiBold : Font.Normal
                            horizontalAlignment: Text.AlignLeft
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 6
                        }
                    }

                    Button {
                        id: navLibraryButton
                        text: "Source Library"
                        checkable: true
                        checked: window.currentPage === 2
                        Layout.fillWidth: true
                        onClicked: window.currentPage = 2
                        Accessible.name: "Navigate to Source Library"
                        padding: 8
                        background: Rectangle {
                            radius: 6
                            color: parent.checked ? "#DBEAFE" : (parent.hovered ? "#E5E7EB" : "#F3F4F6")
                            border.color: parent.checked ? "#93C5FD" : "transparent"
                            border.width: 1
                        }
                        contentItem: Text {
                            text: parent.text
                            color: parent.checked ? "#1D4ED8" : "#1F2937"
                            font.pixelSize: 13
                            font.weight: parent.checked ? Font.DemiBold : Font.Normal
                            horizontalAlignment: Text.AlignLeft
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 6
                        }
                    }

                    Item { Layout.fillHeight: true }

                    Rectangle {
                        Layout.fillWidth: true
                        height: 1
                        color: "#E5E7EB"
                    }

                    Button {
                        id: restartButton
                        text: "Restart Backend"
                        Layout.fillWidth: true
                        enabled: appBridge.backendState !== "starting" && appBridge.backendState !== "restarting"
                        onClicked: appBridge.restartBackend()
                        Accessible.name: "Restart local backend"
                        padding: 8
                        background: Rectangle {
                            radius: 6
                            color: !parent.enabled ? "#F3F4F6" : (parent.hovered ? "#D1D5DB" : "#E5E7EB")
                        }
                        contentItem: Text {
                            text: parent.text
                            color: !parent.enabled ? "#9CA3AF" : "#1F2937"
                            font.pixelSize: 13
                            font.weight: Font.Medium
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }

                    Button {
                        id: stopButton
                        text: "Stop Backend"
                        Layout.fillWidth: true
                        enabled: appBridge.backendState === "running" || appBridge.backendState === "starting" || appBridge.backendState === "restarting"
                        onClicked: appBridge.stopBackend()
                        Accessible.name: "Stop local backend"
                        padding: 8
                        background: Rectangle {
                            radius: 6
                            color: !parent.enabled ? "#F3F4F6" : (parent.hovered ? "#D1D5DB" : "#E5E7EB")
                        }
                        contentItem: Text {
                            text: parent.text
                            color: !parent.enabled ? "#9CA3AF" : "#1F2937"
                            font.pixelSize: 13
                            font.weight: Font.Medium
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }
            }

            Rectangle {
                Layout.fillHeight: true
                width: 1
                color: "#D1D5DB"
            }

            StackLayout {
                id: mainStack
                Layout.fillWidth: true
                Layout.fillHeight: true
                currentIndex: window.currentPage

                ChatPage {}
                SearchPage {}
                SourceLibraryPage {
                    isActivePage: window.currentPage === 2
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            height: 1
            color: "#D1D5DB"
        }

        // Bottom status bar
        Rectangle {
            Layout.fillWidth: true
            height: 30
            color: "#FFFFFF"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 16
                spacing: 12

                Label {
                    id: footerStatusLabel
                    text: "Status: " + appBridge.statusMessage
                    font.pixelSize: 12
                    color: "#4B5563"
                    elide: Text.ElideRight
                    Layout.fillWidth: true
                }

                Label {
                    text: "v1.0 Base UI"
                    font.pixelSize: 12
                    color: "#6B7280"
                }
            }
        }
    }
}
