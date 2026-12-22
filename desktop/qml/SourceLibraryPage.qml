import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Dialogs

Item {
    id: root

    property bool isActivePage: false
    property string pendingDeleteDocId: ""
    property string pendingDeleteDocName: ""
    property string pendingReplaceDocId: ""

    function formatBytes(bytesVal) {
        if (!bytesVal || bytesVal <= 0) {
            return "0 B"
        }
        var units = ["B", "KB", "MB", "GB"]
        var idx = 0
        var val = bytesVal
        while (val >= 1024 && idx < units.length - 1) {
            val = val / 1024
            idx += 1
        }
        if (idx === 0) {
            return Math.round(val) + " B"
        }
        return val.toFixed(1) + " " + units[idx]
    }

    function hasPendingDocs() {
        var docs = appBridge.documents
        for (var i = 0; i < docs.length; i++) {
            var st = docs[i].status
            if (st === "pending" || st === "processing") {
                return true
            }
        }
        return false
    }

    function statusBadgeColor(st) {
        if (st === "active") return "#DCFCE7"
        if (st === "pending" || st === "processing") return "#FEF3C7"
        if (st === "failed") return "#FEE2E2"
        return "#E5E7EB"
    }

    function statusBadgeTextColor(st) {
        if (st === "active") return "#166534"
        if (st === "pending" || st === "processing") return "#92400E"
        if (st === "failed") return "#991B1B"
        return "#374151"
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
        return appBridge.indexStatus === "in_sync" ? "#DCFCE7" : "#FEF3C7"
    }

    function indexBadgeTextColor() {
        if (!appBridge.connected || appBridge.indexStatus === "unavailable" || appBridge.indexStatus === "unknown") {
            return "#4B5563"
        }
        return appBridge.indexStatus === "in_sync" ? "#166534" : "#92400E"
    }

    // Native single-file picker restricted to supported document types.
    FileDialog {
        id: uploadFileDialog
        title: "Select document to upload"
        fileMode: FileDialog.OpenFile
        nameFilters: ["Supported documents (*.pdf *.txt *.docx)"]
        onAccepted: {
            appBridge.uploadDocument(uploadFileDialog.selectedFile.toString())
        }
    }

    // Native single-file picker for replacing an active document.
    FileDialog {
        id: replaceFileDialog
        title: "Select replacement document"
        fileMode: FileDialog.OpenFile
        nameFilters: ["Supported documents (*.pdf *.txt *.docx)"]
        onAccepted: {
            if (root.pendingReplaceDocId !== "") {
                appBridge.replaceDocument(
                    root.pendingReplaceDocId,
                    replaceFileDialog.selectedFile.toString()
                )
            }
            root.pendingReplaceDocId = ""
        }
        onRejected: {
            root.pendingReplaceDocId = ""
        }
    }

    // Delete confirmation dialog (shared light-theme component)
    ConfirmDialog {
        id: deleteConfirmDialog
        objectName: "deleteConfirmDialog"
        title: "Delete Document"
        message: "Remove \"" + root.pendingDeleteDocName + "\" from Source Library and search indexes?"
        confirmText: "Delete"
        destructive: true
        onAccepted: {
            if (root.pendingDeleteDocId !== "") {
                appBridge.deleteDocument(root.pendingDeleteDocId)
            }
            root.pendingDeleteDocId = ""
            root.pendingDeleteDocName = ""
        }
        onRejected: {
            root.pendingDeleteDocId = ""
            root.pendingDeleteDocName = ""
        }
    }

    // Rebuild indexes confirmation dialog
    Dialog {
        id: rebuildConfirmDialog
        title: "Rebuild Indexes"
        modal: true
        anchors.centerIn: parent
        standardButtons: Dialog.Yes | Dialog.No
        onAccepted: appBridge.rebuildIndexes()

        Label {
            text: "Rebuild vector and keyword indexes from active documents? This may take a minute."
            wrapMode: Text.Wrap
            width: 340
        }
    }

    // Narrow 3 s poll ONLY when page is visible, connected, and a doc is pending/processing.
    Timer {
        id: pollTimer
        interval: 3000
        repeat: true
        running: root.isActivePage && appBridge.connected && root.hasPendingDocs()
        onTriggered: {
            if (!appBridge.libraryLoading) {
                appBridge.refreshLibrary()
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12

        // View header
        RowLayout {
            Layout.fillWidth: true
            spacing: 12

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2

                Label {
                    text: "Source Library"
                    font.pixelSize: 20
                    font.weight: Font.DemiBold
                    color: "#111827"
                }

                Label {
                    text: appBridge.lastRefreshedAt !== ""
                        ? "Read-only document view · Last updated: " + appBridge.lastRefreshedAt
                        : "Manage local PDF, TXT, and DOCX documents (upload and indexing actions deferred)."
                    font.pixelSize: 13
                    color: "#4B5563"
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }
            }

            Button {
                id: refreshButton
                text: appBridge.libraryLoading ? "Refreshing…" : "Refresh"
                enabled: appBridge.connected && !appBridge.libraryLoading
                onClicked: appBridge.refreshLibrary()
                Accessible.name: "Refresh Source Library"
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

        // Transient refresh error notice (preserves previously loaded list)
        Rectangle {
            id: libraryErrorBanner
            visible: appBridge.libraryError !== ""
            Layout.fillWidth: true
            implicitHeight: errorLabel.implicitHeight + 14
            color: "#FEF3C7"
            border.color: "#F59E0B"
            border.width: 1
            radius: 6

            Label {
                id: errorLabel
                anchors.fill: parent
                anchors.margins: 7
                text: appBridge.libraryError
                color: "#92400E"
                font.pixelSize: 12
                wrapMode: Text.Wrap
            }
        }

        // Storage & global index summary bar
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: summaryRow.implicitHeight + 20
            color: "#FFFFFF"
            border.color: "#D1D5DB"
            border.width: 1
            radius: 6

            RowLayout {
                id: summaryRow
                anchors.fill: parent
                anchors.margins: 10
                spacing: 16

                ColumnLayout {
                    spacing: 2
                    Label {
                        id: fileCountLabel
                        text: appBridge.connected || appBridge.lastRefreshedAt !== ""
                            ? "Files: " + appBridge.fileCount + " / " + appBridge.maxFiles
                            : "Files: — / 500"
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        color: "#374151"
                    }
                    Label {
                        id: storageLabel
                        text: appBridge.connected || appBridge.lastRefreshedAt !== ""
                            ? "Storage: " + root.formatBytes(appBridge.storageUsedBytes)
                              + " / " + root.formatBytes(appBridge.storageLimitBytes)
                              + " (" + root.formatBytes(appBridge.storageRemainingBytes) + " free)"
                            : "Storage: — / 1 GB (unavailable)"
                        font.pixelSize: 12
                        color: "#6B7280"
                    }
                }

                ProgressBar {
                    Layout.fillWidth: true
                    from: 0.0
                    to: 1.0
                    value: appBridge.storageLimitBytes > 0
                        ? Math.min(1.0, appBridge.storageUsedBytes / appBridge.storageLimitBytes)
                        : 0.0
                    Accessible.name: "Storage usage"
                }

                StatusBadge {
                    text: root.indexBadgeText()
                    badgeColor: root.indexBadgeColor()
                    textColor: root.indexBadgeTextColor()
                }

                Button {
                    id: rebuildIndexesButton
                    text: appBridge.rebuildingIndexes ? "Rebuilding…" : "Rebuild Indexes"
                    enabled: appBridge.connected && !appBridge.rebuildingIndexes && !appBridge.uploading && !appBridge.managingDocument
                    onClicked: rebuildConfirmDialog.open()
                    Accessible.name: "Rebuild indexes"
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

        // Upload area (single-file PDF, TXT, or DOCX via native FileDialog)
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: uploadColumn.implicitHeight + 24
            color: "#F9FAFB"
            border.color: "#D1D5DB"
            border.width: 1
            radius: 6

            ColumnLayout {
                id: uploadColumn
                anchors.fill: parent
                anchors.margins: 12
                spacing: 6

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12

                    Label {
                        Layout.fillWidth: true
                        text: appBridge.uploading
                            ? "Uploading document to Source Library…"
                            : "Upload a PDF, TXT, or DOCX file (max 100 MB per file)."
                        color: "#4B5563"
                        font.pixelSize: 13
                        wrapMode: Text.Wrap
                    }

                    Button {
                        id: uploadButton
                        text: appBridge.uploading ? "Uploading…" : "Upload Document"
                        enabled: appBridge.connected && !appBridge.uploading
                        onClicked: uploadFileDialog.open()
                        Accessible.name: "Upload document"
                        padding: 8
                        background: Rectangle {
                            radius: 6
                            color: !parent.enabled ? "#E5E7EB" : (parent.hovered ? "#1D4ED8" : "#2563EB")
                        }
                        contentItem: Text {
                            text: parent.text
                            color: !parent.enabled ? "#6B7280" : "#FFFFFF"
                            font.pixelSize: 13
                            font.weight: Font.Medium
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }

                Label {
                    id: uploadStatusLabel
                    visible: appBridge.uploadStatus !== ""
                    Layout.fillWidth: true
                    text: appBridge.uploadStatus
                    color: "#166534"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }

                Label {
                    id: uploadErrorLabel
                    visible: appBridge.uploadError !== ""
                    Layout.fillWidth: true
                    text: appBridge.uploadError
                    color: "#991B1B"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }

                Label {
                    id: manageStatusLabel
                    visible: appBridge.manageStatus !== ""
                    Layout.fillWidth: true
                    text: appBridge.manageStatus
                    color: appBridge.manageStatus.indexOf("pending") !== -1 || appBridge.manageStatus.indexOf("issues") !== -1
                        ? "#92400E"
                        : "#166534"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }

                Label {
                    id: manageErrorLabel
                    visible: appBridge.manageError !== ""
                    Layout.fillWidth: true
                    text: appBridge.manageError
                    color: "#991B1B"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }
            }
        }

        // Document list
        Frame {
            Layout.fillWidth: true
            Layout.fillHeight: true
            background: Rectangle {
                color: "#FFFFFF"
                border.color: "#D1D5DB"
                border.width: 1
                radius: 6
            }

            ColumnLayout {
                anchors.fill: parent
                spacing: 8

                // Column header
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8

                    Label { text: "Filename"; font.weight: Font.DemiBold; font.pixelSize: 12; color: "#374151"; Layout.fillWidth: true; Layout.preferredWidth: 3 }
                    Label { text: "Type"; font.weight: Font.DemiBold; font.pixelSize: 12; color: "#374151"; Layout.preferredWidth: 64 }
                    Label { text: "Size"; font.weight: Font.DemiBold; font.pixelSize: 12; color: "#374151"; Layout.preferredWidth: 84 }
                    Label { text: "Chunks"; font.weight: Font.DemiBold; font.pixelSize: 12; color: "#374151"; Layout.preferredWidth: 68 }
                    Label { text: "Status"; font.weight: Font.DemiBold; font.pixelSize: 12; color: "#374151"; Layout.preferredWidth: 100 }
                    Label { text: "Actions"; font.weight: Font.DemiBold; font.pixelSize: 12; color: "#374151"; Layout.preferredWidth: 200 }
                }

                Rectangle {
                    Layout.fillWidth: true
                    height: 1
                    color: "#E5E7EB"
                }

                // Empty / Loading / Disconnected state
                Label {
                    visible: appBridge.documents.length === 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    verticalAlignment: Text.AlignVCenter
                    horizontalAlignment: Text.AlignHCenter
                    text: !appBridge.connected && appBridge.lastRefreshedAt === ""
                        ? "Start the backend to load your Source Library."
                        : (appBridge.libraryLoading
                            ? "Loading documents…"
                            : "Your Source Library is empty.\n\nUpload will be enabled in a follow-on step.")
                    color: "#6B7280"
                    wrapMode: Text.Wrap
                    font.pixelSize: 13
                }

                // Populated document rows
                ListView {
                    id: documentListView
                    visible: appBridge.documents.length > 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    spacing: 4
                    model: appBridge.documents

                    delegate: Rectangle {
                        width: documentListView.width
                        implicitHeight: rowColumn.implicitHeight + 12
                        color: index % 2 === 0 ? "#FFFFFF" : "#F9FAFB"
                        radius: 4

                        ColumnLayout {
                            id: rowColumn
                            anchors.fill: parent
                            anchors.margins: 6
                            spacing: 2

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                Label {
                                    text: modelData.original_filename || "unnamed"
                                    font.pixelSize: 13
                                    color: "#111827"
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                    Layout.preferredWidth: 3
                                }

                                Label {
                                    text: (modelData.file_type || "").toUpperCase()
                                    font.pixelSize: 12
                                    color: "#374151"
                                    Layout.preferredWidth: 64
                                }

                                Label {
                                    text: root.formatBytes(modelData.file_size_bytes || 0)
                                    font.pixelSize: 12
                                    color: "#374151"
                                    Layout.preferredWidth: 84
                                }

                                Label {
                                    text: modelData.chunk_count !== undefined ? String(modelData.chunk_count) : "0"
                                    font.pixelSize: 12
                                    color: "#374151"
                                    Layout.preferredWidth: 68
                                }

                                StatusBadge {
                                    text: modelData.status || "unknown"
                                    badgeColor: root.statusBadgeColor(modelData.status)
                                    textColor: root.statusBadgeTextColor(modelData.status)
                                    Layout.preferredWidth: 100
                                }

                                RowLayout {
                                    Layout.preferredWidth: 200
                                    spacing: 4

                                    Button {
                                        text: "Open"
                                        font.pixelSize: 11
                                        leftPadding: 8
                                        rightPadding: 8
                                        topPadding: 5
                                        bottomPadding: 5
                                        enabled: appBridge.connected
                                            && modelData.status !== "deleted"
                                            && (modelData.file_type === "pdf" || modelData.file_type === "txt" || modelData.file_type === "docx")
                                        onClicked: appBridge.openDocument(modelData.id)
                                        Accessible.name: "Open " + (modelData.original_filename || "document")
                                        background: Rectangle {
                                            radius: 5
                                            color: !parent.enabled ? "#F3F4F6" : (parent.hovered ? "#D1D5DB" : "#E5E7EB")
                                        }
                                        contentItem: Text {
                                            text: parent.text
                                            color: !parent.enabled ? "#9CA3AF" : "#1F2937"
                                            font.pixelSize: 11
                                            font.weight: Font.Medium
                                            horizontalAlignment: Text.AlignHCenter
                                            verticalAlignment: Text.AlignVCenter
                                        }
                                    }

                                    Button {
                                        text: "Replace"
                                        font.pixelSize: 11
                                        leftPadding: 8
                                        rightPadding: 8
                                        topPadding: 5
                                        bottomPadding: 5
                                        enabled: appBridge.connected
                                            && modelData.status === "active"
                                            && !appBridge.managingDocument
                                            && !appBridge.rebuildingIndexes
                                        onClicked: {
                                            root.pendingReplaceDocId = modelData.id
                                            replaceFileDialog.open()
                                        }
                                        Accessible.name: "Replace " + (modelData.original_filename || "document")
                                        background: Rectangle {
                                            radius: 5
                                            color: !parent.enabled ? "#F3F4F6" : (parent.hovered ? "#D1D5DB" : "#E5E7EB")
                                        }
                                        contentItem: Text {
                                            text: parent.text
                                            color: !parent.enabled ? "#9CA3AF" : "#1F2937"
                                            font.pixelSize: 11
                                            font.weight: Font.Medium
                                            horizontalAlignment: Text.AlignHCenter
                                            verticalAlignment: Text.AlignVCenter
                                        }
                                    }

                                    Button {
                                        text: "Delete"
                                        font.pixelSize: 11
                                        leftPadding: 8
                                        rightPadding: 8
                                        topPadding: 5
                                        bottomPadding: 5
                                        enabled: appBridge.connected
                                            && modelData.status !== "processing"
                                            && !appBridge.managingDocument
                                            && !appBridge.rebuildingIndexes
                                        onClicked: {
                                            root.pendingDeleteDocId = modelData.id
                                            root.pendingDeleteDocName = modelData.original_filename || "document"
                                            deleteConfirmDialog.open()
                                        }
                                        Accessible.name: "Delete " + (modelData.original_filename || "document")
                                        background: Rectangle {
                                            radius: 5
                                            color: !parent.enabled ? "#F3F4F6" : (parent.hovered ? "#FECACA" : "#FEE2E2")
                                            border.color: !parent.enabled ? "transparent" : "#FCA5A5"
                                            border.width: 1
                                        }
                                        contentItem: Text {
                                            text: parent.text
                                            color: !parent.enabled ? "#9CA3AF" : "#991B1B"
                                            font.pixelSize: 11
                                            font.weight: Font.Medium
                                            horizontalAlignment: Text.AlignHCenter
                                            verticalAlignment: Text.AlignVCenter
                                        }
                                    }
                                }
                            }

                            Label {
                                visible: (modelData.status === "failed") && Boolean(modelData.error_message)
                                text: modelData.error_message || ""
                                font.pixelSize: 11
                                color: "#991B1B"
                                wrapMode: Text.Wrap
                                Layout.fillWidth: true
                            }
                        }
                    }
                }
            }
        }
    }
}
