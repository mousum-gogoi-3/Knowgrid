import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: root

    property bool answerCopied: false
    property bool historyOpen: false
    property string pendingRenameChatId: ""
    property string pendingRenameError: ""
    property string pendingDeleteChatId: ""
    property string pendingDeleteChatTitle: ""

    function copyAnswerText(text) {
        if (appBridge.copyToClipboard(text)) {
            root.answerCopied = true
            copiedResetTimer.restart()
        }
    }

    function formatTimestamp(iso) {
        if (!iso) return ""
        var s = String(iso)
        return s.length >= 16 ? s.substring(0, 10) + " " + s.substring(11, 16) : s
    }

    function answerDisplayText() {
        if (appBridge.chatAnswer.length > 0) {
            return appBridge.chatAnswer
        }
        if (appBridge.chatIncomplete && appBridge.chatVerificationStatus === "incomplete") {
            return "(Generation interrupted before output.)"
        }
        if (appBridge.chatStreaming) {
            return "Waiting for response…"
        }
        if (appBridge.connected) {
            return "Ask a question to get a grounded answer with source citations."
        }
        return "Start the backend to ask questions about your Source Library."
    }

    function messageDisplayText(msg) {
        var content = String(msg.content || "")
        if (content.length > 0) {
            return content
        }
        if (msg.role === "assistant" && msg.verification_status === "incomplete") {
            return "(Generation interrupted before output.)"
        }
        return ""
    }

    Timer {
        id: copiedResetTimer
        interval: 1500
        repeat: false
        onTriggered: root.answerCopied = false
    }

    Connections {
        target: appBridge
        function onChatAnswerChanged() {
            if (appBridge.chatAnswer.length === 0) {
                copiedResetTimer.stop()
                root.answerCopied = false
            }
        }
    }

    function verificationBadgeText() {
        if (appBridge.chatIncomplete) {
            return "Incomplete & Unverified"
        }
        var st = appBridge.chatVerificationStatus
        if (st === "supported") return "Supported"
        if (st === "partially_supported") return "Partially Supported"
        if (st === "unsupported") return "Unsupported"
        if (st === "conflicting") return "Conflicting Evidence"
        if (st === "incomplete") return "Incomplete & Unverified"
        if (st === "unverified") return "Unverified"
        if (st === "verified") return "Supported"
        if (st === "partial") return "Partially Supported"
        return "Unverified"
    }

    function verificationBadgeColor() {
        if (appBridge.chatIncomplete || appBridge.chatVerificationStatus === "incomplete") {
            return "#FEF3C7"
        }
        var st = appBridge.chatVerificationStatus
        if (st === "supported" || st === "verified") return "#DCFCE7"
        if (st === "partially_supported" || st === "partial") return "#FEF3C7"
        if (st === "unsupported") return "#FEE2E2"
        if (st === "conflicting") return "#FFEDD5"
        return "#E5E7EB"
    }

    function verificationBadgeTextColor() {
        if (appBridge.chatIncomplete || appBridge.chatVerificationStatus === "incomplete") {
            return "#92400E"
        }
        var st = appBridge.chatVerificationStatus
        if (st === "supported" || st === "verified") return "#166534"
        if (st === "partially_supported" || st === "partial") return "#92400E"
        if (st === "unsupported") return "#991B1B"
        if (st === "conflicting") return "#9A3412"
        return "#374151"
    }

    // Rename conversation dialog (explicit light-theme contrast for Basic style)
    Dialog {
        id: renameChatDialog
        objectName: "renameChatDialog"
        title: "Rename Conversation"
        modal: true
        anchors.centerIn: Overlay.overlay
        width: 360
        standardButtons: Dialog.Cancel | Dialog.Save

        background: Rectangle {
            color: "#FFFFFF"
            border.color: "#D1D5DB"
            border.width: 1
            radius: 8
        }

        header: Label {
            text: renameChatDialog.title
            color: "#111827"
            font.pixelSize: 15
            font.weight: Font.DemiBold
            leftPadding: 16
            rightPadding: 16
            topPadding: 14
            bottomPadding: 8
        }

        onAccepted: {
            var trimmed = renameInput.text.trim()
            if (trimmed.length === 0) {
                root.pendingRenameError = "Title must not be empty."
                renameChatDialog.open()
                return
            }
            if (trimmed.length > 120) {
                root.pendingRenameError = "Title must be 120 characters or fewer."
                renameChatDialog.open()
                return
            }
            root.pendingRenameError = ""
            appBridge.renameChat(root.pendingRenameChatId, trimmed)
        }

        ColumnLayout {
            width: parent.width
            spacing: 8

            TextField {
                id: renameInput
                objectName: "renameInput"
                Layout.fillWidth: true
                placeholderText: "Conversation title"
                color: "#111827"
                placeholderTextColor: "#6B7280"
                Accessible.name: "Conversation title input"
                background: Rectangle {
                    color: "#FFFFFF"
                    border.color: "#D1D5DB"
                    border.width: 1
                    radius: 6
                }
            }

            Label {
                visible: root.pendingRenameError !== ""
                Layout.fillWidth: true
                text: root.pendingRenameError
                color: "#991B1B"
                font.pixelSize: 12
                wrapMode: Text.Wrap
            }
        }
    }

    // Delete conversation confirmation dialog (shared light-theme component)
    ConfirmDialog {
        id: deleteChatDialog
        objectName: "deleteChatDialog"
        title: "Delete Conversation"
        message: "Delete \"" + root.pendingDeleteChatTitle + "\" and all its messages?\n\nYour Source Library documents will not be affected."
        confirmText: "Delete"
        destructive: true
        onAccepted: {
            if (root.pendingDeleteChatId !== "") {
                appBridge.deleteChat(root.pendingDeleteChatId)
            }
            root.pendingDeleteChatId = ""
            root.pendingDeleteChatTitle = ""
        }
        onRejected: {
            root.pendingDeleteChatId = ""
            root.pendingDeleteChatTitle = ""
        }
    }

    SplitView {
        id: workspaceSplitView
        objectName: "workspaceSplitView"
        anchors.fill: parent
        anchors.margins: 16
        orientation: Qt.Horizontal

        handle: Rectangle {
            implicitWidth: 10
            implicitHeight: 10
            color: "transparent"

            Rectangle {
                anchors.centerIn: parent
                width: 4
                height: Math.min(48, Math.max(20, parent.height * 0.15))
                radius: 2
                color: SplitHandle.pressed ? "#1D4ED8" : (SplitHandle.hovered ? "#2563EB" : "#D1D5DB")
            }

            HoverHandler {
                cursorShape: Qt.SplitHCursor
            }
        }

        // Collapsible Conversation History Panel
        Frame {
            id: historyPanel
            objectName: "historyPanel"
            visible: root.historyOpen
            SplitView.preferredWidth: 230
            SplitView.minimumWidth: 190
            SplitView.maximumWidth: Math.max(190, Math.min(460, Math.floor(workspaceSplitView.width * 0.45)))
            background: Rectangle {
                color: "#FFFFFF"
                border.color: "#D1D5DB"
                border.width: 1
                radius: 6
            }

            ColumnLayout {
                anchors.fill: parent
                spacing: 8

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6

                    Label {
                        text: "History"
                        font.pixelSize: 14
                        font.weight: Font.DemiBold
                        color: "#111827"
                    }

                    Item { Layout.fillWidth: true }

                    Button {
                        id: refreshChatsButton
                        objectName: "refreshChatsButton"
                        text: "Refresh"
                        enabled: appBridge.connected && !appBridge.chatsLoading
                        padding: 4
                        onClicked: appBridge.refreshChats()
                        Accessible.name: "Refresh conversation history"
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
                }

                Rectangle {
                    Layout.fillWidth: true
                    height: 1
                    color: "#E5E7EB"
                }

                Rectangle {
                    visible: appBridge.chatsError !== ""
                    Layout.fillWidth: true
                    implicitHeight: chatsErrorLabel.implicitHeight + 8
                    color: "#FEE2E2"
                    border.color: "#EF4444"
                    border.width: 1
                    radius: 4

                    Label {
                        id: chatsErrorLabel
                        anchors.fill: parent
                        anchors.margins: 4
                        text: appBridge.chatsError
                        color: "#991B1B"
                        font.pixelSize: 11
                        wrapMode: Text.Wrap
                    }
                }

                Label {
                    visible: appBridge.chatsLoading && appBridge.chats.length === 0
                    Layout.fillWidth: true
                    text: "Loading conversations…"
                    color: "#6B7280"
                    font.pixelSize: 12
                }

                Label {
                    objectName: "emptyHistoryLabel"
                    visible: !appBridge.chatsLoading && appBridge.chats.length === 0 && appBridge.chatsError === ""
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    text: "No saved conversations yet."
                    color: "#6B7280"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }

                ListView {
                    id: historyListView
                    objectName: "historyListView"
                    visible: appBridge.chats.length > 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    spacing: 6
                    model: appBridge.chats

                    delegate: Rectangle {
                        width: historyListView.width
                        implicitHeight: histCol.implicitHeight + 10
                        radius: 5
                        color: modelData.id === appBridge.activeChatId ? "#DBEAFE" : "#F9FAFB"
                        border.color: modelData.id === appBridge.activeChatId ? "#93C5FD" : "#E5E7EB"
                        border.width: 1

                        ColumnLayout {
                            id: histCol
                            anchors.fill: parent
                            anchors.margins: 6
                            spacing: 4

                            MouseArea {
                                Layout.fillWidth: true
                                implicitHeight: histTitleLabel.implicitHeight + histMetaLabel.implicitHeight + 2
                                cursorShape: Qt.PointingHandCursor
                                onClicked: appBridge.openChat(modelData.id)

                                ColumnLayout {
                                    anchors.fill: parent
                                    spacing: 1

                                    Label {
                                        id: histTitleLabel
                                        Layout.fillWidth: true
                                        text: modelData.title || "New Chat"
                                        font.pixelSize: 12
                                        font.weight: modelData.id === appBridge.activeChatId ? Font.DemiBold : Font.Normal
                                        color: modelData.id === appBridge.activeChatId ? "#1D4ED8" : "#111827"
                                        elide: Text.ElideRight
                                    }

                                    Label {
                                        id: histMetaLabel
                                        Layout.fillWidth: true
                                        text: (modelData.message_count || 0) + " msg"
                                              + (modelData.updated_at ? " · " + root.formatTimestamp(modelData.updated_at) : "")
                                        font.pixelSize: 10
                                        color: "#6B7280"
                                        elide: Text.ElideRight
                                    }
                                }
                            }

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 4

                                Button {
                                    text: "Rename"
                                    padding: 3
                                    onClicked: {
                                        root.pendingRenameChatId = modelData.id
                                        root.pendingRenameError = ""
                                        renameInput.text = modelData.title || ""
                                        renameChatDialog.open()
                                    }
                                    background: Rectangle {
                                        radius: 4
                                        color: parent.hovered ? "#D1D5DB" : "#E5E7EB"
                                    }
                                    contentItem: Text {
                                        text: parent.text
                                        color: "#1F2937"
                                        font.pixelSize: 10
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                }

                                Button {
                                    text: "Delete"
                                    padding: 3
                                    onClicked: {
                                        root.pendingDeleteChatId = modelData.id
                                        root.pendingDeleteChatTitle = modelData.title || "New Chat"
                                        deleteChatDialog.open()
                                    }
                                    background: Rectangle {
                                        radius: 4
                                        color: parent.hovered ? "#FECACA" : "#FEE2E2"
                                    }
                                    contentItem: Text {
                                        text: parent.text
                                        color: "#991B1B"
                                        font.pixelSize: 10
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                }

                                Item { Layout.fillWidth: true }
                            }
                        }
                    }
                }
            }
        }

        // Main Ask / RAG workspace
        ColumnLayout {
            id: chatWorkspace
            objectName: "chatWorkspace"
            SplitView.fillWidth: true
            SplitView.minimumWidth: 380
            spacing: 12

            // View header
            RowLayout {
                Layout.fillWidth: true
                spacing: 8

                ColumnLayout {
                    Layout.fillWidth: true
                    Layout.minimumWidth: 0
                    spacing: 2

                    Label {
                        text: "Ask / RAG"
                        font.pixelSize: 20
                        font.weight: Font.DemiBold
                        color: "#111827"
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        elide: Text.ElideRight
                    }

                    Label {
                        text: "Grounded answers from your Source Library."
                        font.pixelSize: 13
                        color: "#4B5563"
                        wrapMode: Text.Wrap
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                    }
                }

                Button {
                    id: historyToggleButton
                    objectName: "historyToggleButton"
                    text: root.historyOpen ? "Hide History" : "History"
                    padding: 6
                    onClicked: {
                        root.historyOpen = !root.historyOpen
                        if (root.historyOpen && appBridge.connected) {
                            appBridge.refreshChats()
                        }
                    }
                    Accessible.name: "Toggle conversation history panel"
                    background: Rectangle {
                        radius: 6
                        color: root.historyOpen ? "#DBEAFE" : (parent.hovered ? "#D1D5DB" : "#E5E7EB")
                        border.color: root.historyOpen ? "#93C5FD" : "transparent"
                        border.width: 1
                    }
                    contentItem: Text {
                        text: parent.text
                        color: root.historyOpen ? "#1D4ED8" : "#1F2937"
                        font.pixelSize: 12
                        font.weight: Font.Medium
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }

                Button {
                    id: newChatButton
                    objectName: "newChatButton"
                    text: "New Chat"
                    padding: 6
                    onClicked: {
                        appBridge.newChat()
                        questionInput.text = ""
                        root.answerCopied = false
                    }
                    Accessible.name: "Start a new conversation"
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
            }

            // Resizable vertical workspace: Query input | Answer & Citations
            SplitView {
                id: chatVerticalSplitView
                objectName: "chatVerticalSplitView"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.fillHeight: true
                clip: true
                orientation: Qt.Vertical

                handle: Rectangle {
                    implicitWidth: 10
                    implicitHeight: 10
                    color: "transparent"

                    Rectangle {
                        anchors.centerIn: parent
                        height: 4
                        width: Math.min(64, Math.max(24, parent.width * 0.12))
                        radius: 2
                        color: SplitHandle.pressed ? "#1D4ED8" : (SplitHandle.hovered ? "#2563EB" : "#D1D5DB")
                    }

                    HoverHandler {
                        cursorShape: Qt.SplitVCursor
                    }
                }

                // Question input row (resizable vertically)
                RowLayout {
                    id: queryPanel
                    objectName: "queryPanel"
                    SplitView.preferredHeight: 118
                    SplitView.minimumHeight: 112
                    SplitView.maximumHeight: Math.max(120, Math.floor(chatVerticalSplitView.height * 0.55))
                    spacing: 8

                    ScrollView {
                        Layout.fillWidth: true
                        Layout.minimumWidth: 0
                        Layout.fillHeight: true
                        clip: true

                        TextArea {
                        id: questionInput
                        objectName: "questionInput"
                        placeholderText: "Ask a question about your documents… (Enter to send, Shift+Enter for newline)"
                        color: "#111827"
                        placeholderTextColor: "#6B7280"
                        wrapMode: Text.Wrap
                        Accessible.name: "Question input"
                        Keys.onPressed: function(event) {
                            if ((event.key === Qt.Key_Return || event.key === Qt.Key_Enter)
                                && !(event.modifiers & Qt.ShiftModifier)) {
                                event.accepted = true
                                if (askButton.enabled) {
                                    appBridge.askQuestion(questionInput.text)
                                }
                            }
                        }
                        background: Rectangle {
                            color: "#FFFFFF"
                            border.color: "#D1D5DB"
                            border.width: 1
                            radius: 6
                        }
                    }
                }

                    ColumnLayout {
                        Layout.alignment: Qt.AlignTop
                        spacing: 6

                        Button {
                        id: askButton
                        text: appBridge.chatStreaming ? "Asking…" : "Ask"
                        enabled: appBridge.connected && !appBridge.chatStreaming && questionInput.text.trim().length > 0
                        Layout.preferredWidth: 88
                        padding: 8
                        onClicked: appBridge.askQuestion(questionInput.text)
                        Accessible.name: "Submit question"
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

                    Button {
                        id: stopButton
                        text: "Stop"
                        enabled: appBridge.chatStreaming
                        Layout.preferredWidth: 88
                        padding: 8
                        onClicked: appBridge.stopGeneration()
                        Accessible.name: "Stop generation"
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
                        id: clearButton
                        text: "Clear"
                        enabled: !appBridge.chatStreaming && (appBridge.chatAnswer.length > 0 || appBridge.chatCitations.length > 0 || appBridge.chatError.length > 0 || appBridge.chatRetrievalWarning.length > 0)
                        Layout.preferredWidth: 88
                        padding: 8
                        onClicked: {
                            appBridge.clearChat()
                            questionInput.text = ""
                        }
                        Accessible.name: "Clear answer and citations"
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

                // Answer, banners, thread view & citations area
                ColumnLayout {
                    id: answerAreaContainer
                    objectName: "answerAreaContainer"
                    SplitView.fillHeight: true
                    SplitView.minimumHeight: 160
                    spacing: 12

                    // Retrieval warning banner
                    Rectangle {
                id: retrievalWarningBanner
                visible: appBridge.chatRetrievalWarning !== ""
                Layout.fillWidth: true
                implicitHeight: retrievalWarningLabel.implicitHeight + 12
                color: "#FEF3C7"
                border.color: "#F59E0B"
                border.width: 1
                radius: 6

                Label {
                    id: retrievalWarningLabel
                    anchors.fill: parent
                    anchors.margins: 6
                    text: appBridge.chatRetrievalWarning
                    color: "#92400E"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }
            }

            // History save warning banner (non-fatal)
            Rectangle {
                id: historyWarningBanner
                visible: appBridge.chatHistoryWarning !== ""
                Layout.fillWidth: true
                implicitHeight: historyWarningLabel.implicitHeight + 12
                color: "#FEF3C7"
                border.color: "#F59E0B"
                border.width: 1
                radius: 6

                Label {
                    id: historyWarningLabel
                    anchors.fill: parent
                    anchors.margins: 6
                    text: appBridge.chatHistoryWarning
                    color: "#92400E"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }
            }

            // Error banner
            Rectangle {
                id: chatErrorBanner
                visible: appBridge.chatError !== ""
                Layout.fillWidth: true
                implicitHeight: chatErrorLabel.implicitHeight + 12
                color: "#FEE2E2"
                border.color: "#EF4444"
                border.width: 1
                radius: 6

                Label {
                    id: chatErrorLabel
                    anchors.fill: parent
                    anchors.margins: 6
                    text: appBridge.chatError
                    color: "#991B1B"
                    font.pixelSize: 12
                    wrapMode: Text.Wrap
                }
            }

            // Resizable vertical workspace: Conversation transcript | Answer & Citations
            SplitView {
                id: transcriptAnswerSplitView
                objectName: "transcriptAnswerSplitView"
                Layout.fillWidth: true
                Layout.minimumWidth: 0
                Layout.fillHeight: true
                clip: true
                orientation: Qt.Vertical

                handle: Rectangle {
                    implicitWidth: 10
                    implicitHeight: 10
                    color: "transparent"

                    Rectangle {
                        anchors.centerIn: parent
                        height: 4
                        width: Math.min(64, Math.max(24, parent.width * 0.12))
                        radius: 2
                        color: SplitHandle.pressed ? "#1D4ED8" : (SplitHandle.hovered ? "#2563EB" : "#D1D5DB")
                    }

                    HoverHandler {
                        cursorShape: Qt.SplitVCursor
                    }
                }

                // Compact chronological thread view (when a saved conversation is open)
                Frame {
                    id: threadFrame
                    objectName: "threadFrame"
                    visible: appBridge.chatMessages.length > 0
                    SplitView.preferredHeight: 140
                    SplitView.minimumHeight: 60
                    SplitView.maximumHeight: Math.max(60, Math.floor(transcriptAnswerSplitView.height * 0.65))
                    background: Rectangle {
                    color: "#F9FAFB"
                    border.color: "#E5E7EB"
                    border.width: 1
                    radius: 6
                }

                ListView {
                    id: threadListView
                    objectName: "conversationMessagesListView"
                    anchors.fill: parent
                    clip: true
                    spacing: 6
                    model: appBridge.chatMessages

                    delegate: Rectangle {
                        width: threadListView.width
                        implicitHeight: msgCol.implicitHeight + 8
                        radius: 4
                        color: modelData.role === "user" ? "#EEF2FF" : "#FFFFFF"
                        border.color: "#E5E7EB"
                        border.width: 1

                        ColumnLayout {
                            id: msgCol
                            anchors.fill: parent
                            anchors.margins: 4
                            spacing: 2

                            Label {
                                text: modelData.role === "user"
                                    ? "You"
                                    : ("Assistant" + (modelData.verification_status === "incomplete" ? " (Incomplete)" : ""))
                                font.pixelSize: 10
                                font.weight: Font.DemiBold
                                color: modelData.role === "user" ? "#1D4ED8" : "#374151"
                            }

                            Label {
                                Layout.fillWidth: true
                                text: root.messageDisplayText(modelData)
                                font.pixelSize: 12
                                color: (modelData.content && String(modelData.content).length > 0) ? "#111827" : "#6B7280"
                                wrapMode: Text.Wrap
                            }
                        }
                    }
                }
            }

            // Answer + Citations split
            RowLayout {
                id: answerCitationsRow
                objectName: "answerCitationsRow"
                SplitView.fillHeight: true
                SplitView.minimumHeight: 90
                spacing: 12

                // Answer display card
                Frame {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    Layout.preferredWidth: 2
                    background: Rectangle {
                        color: "#FFFFFF"
                        border.color: "#D1D5DB"
                        border.width: 1
                        radius: 6
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 8

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8

                            Label {
                                text: "Answer"
                                font.pixelSize: 14
                                font.weight: Font.DemiBold
                                color: "#111827"
                            }

                            Item { Layout.fillWidth: true }

                            Button {
                                id: copyAnswerButton
                                objectName: "copyAnswerButton"
                                text: root.answerCopied ? "Copied!" : "Copy Answer"
                                enabled: appBridge.chatAnswer.length > 0
                                padding: 6
                                onClicked: root.copyAnswerText(appBridge.chatAnswer)
                                Accessible.name: "Copy complete answer"
                                background: Rectangle {
                                    radius: 6
                                    color: !parent.enabled ? "#F3F4F6" : (parent.hovered ? "#D1D5DB" : "#E5E7EB")
                                }
                                contentItem: Text {
                                    text: parent.text
                                    color: !parent.enabled ? "#9CA3AF" : "#1F2937"
                                    font.pixelSize: 12
                                    font.weight: Font.Medium
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }

                            StatusBadge {
                                id: verificationBadge
                                text: root.verificationBadgeText()
                                badgeColor: root.verificationBadgeColor()
                                textColor: root.verificationBadgeTextColor()
                            }
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            height: 1
                            color: "#E5E7EB"
                        }

                        ScrollView {
                            id: answerScroll
                            Layout.fillWidth: true
                            Layout.fillHeight: true

                            TextEdit {
                                id: answerText
                                objectName: "answerText"
                                width: answerScroll.availableWidth
                                text: root.answerDisplayText()
                                textFormat: TextEdit.PlainText
                                readOnly: true
                                selectByMouse: true
                                selectByKeyboard: true
                                activeFocusOnPress: true
                                wrapMode: TextEdit.Wrap
                                color: appBridge.chatAnswer.length > 0 ? "#111827" : "#6B7280"
                                selectedTextColor: "#FFFFFF"
                                selectionColor: "#2563EB"
                                font.pixelSize: 13
                                padding: 0
                                Accessible.name: "Answer text"

                                MouseArea {
                                    anchors.fill: parent
                                    acceptedButtons: Qt.RightButton
                                    cursorShape: Qt.IBeamCursor
                                    onClicked: function(mouse) {
                                        if (appBridge.chatAnswer.length > 0 && mouse.button === Qt.RightButton) {
                                            answerText.forceActiveFocus()
                                            answerContextMenu.popup()
                                        }
                                    }
                                }

                                Menu {
                                    id: answerContextMenu
                                    objectName: "answerContextMenu"

                                    MenuItem {
                                        id: copyMenuItem
                                        objectName: "copyMenuItem"
                                        text: "Copy"
                                        enabled: appBridge.chatAnswer.length > 0
                                        onTriggered: {
                                            var textToCopy = answerText.selectedText.length > 0
                                                ? answerText.selectedText
                                                : appBridge.chatAnswer
                                            root.copyAnswerText(textToCopy)
                                        }
                                    }

                                    MenuItem {
                                        id: selectAllMenuItem
                                        objectName: "selectAllMenuItem"
                                        text: "Select All"
                                        enabled: appBridge.chatAnswer.length > 0
                                        onTriggered: {
                                            answerText.forceActiveFocus()
                                            answerText.selectAll()
                                        }
                                    }
                                }
                            }
                        }

                        // Verification warnings (when supplied)
                        Label {
                            id: verificationWarningsLabel
                            visible: appBridge.chatVerificationWarnings.length > 0
                            Layout.fillWidth: true
                            text: appBridge.chatVerificationWarnings.join("\n")
                            font.pixelSize: 11
                            color: "#92400E"
                            wrapMode: Text.Wrap
                        }

                        Label {
                            Layout.fillWidth: true
                            visible: appBridge.chatIncomplete
                            text: "This response was stopped or interrupted before completion and is marked \"Incomplete & Unverified\"."
                            font.pixelSize: 11
                            color: "#92400E"
                            wrapMode: Text.Wrap
                        }
                    }
                }

                // Citations panel
                Frame {
                    Layout.fillHeight: true
                    Layout.preferredWidth: 260
                    Layout.minimumWidth: 200
                    background: Rectangle {
                        color: "#FFFFFF"
                        border.color: "#D1D5DB"
                        border.width: 1
                        radius: 6
                    }

                    ColumnLayout {
                        anchors.fill: parent
                        spacing: 8

                        Label {
                            text: "Citations"
                            font.pixelSize: 14
                            font.weight: Font.DemiBold
                            color: "#111827"
                        }

                        Rectangle {
                            Layout.fillWidth: true
                            height: 1
                            color: "#E5E7EB"
                        }

                        Label {
                            visible: appBridge.chatCitations.length === 0
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            text: "No citations yet.\n\nNumbered sources ([1], [2], …) with filename, page, and snippet will appear here."
                            color: "#6B7280"
                            wrapMode: Text.Wrap
                            font.pixelSize: 12
                        }

                        ListView {
                            id: citationsListView
                            visible: appBridge.chatCitations.length > 0
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            clip: true
                            spacing: 8
                            model: appBridge.chatCitations

                            delegate: Rectangle {
                                width: citationsListView.width
                                implicitHeight: citeCol.implicitHeight + 12
                                color: "#F9FAFB"
                                border.color: "#E5E7EB"
                                border.width: 1
                                radius: 4

                                ColumnLayout {
                                    id: citeCol
                                    anchors.fill: parent
                                    anchors.margins: 6
                                    spacing: 2

                                    Label {
                                        Layout.fillWidth: true
                                        text: "[" + modelData.index + "] " + (modelData.filename || "unknown")
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                        color: "#111827"
                                        elide: Text.ElideRight
                                    }

                                    Label {
                                        Layout.fillWidth: true
                                        text: "Page: " + (modelData.page_number !== null && modelData.page_number !== undefined ? modelData.page_number : "N/A")
                                              + (modelData.section_title ? " · " + modelData.section_title : "")
                                        font.pixelSize: 11
                                        color: "#4B5563"
                                        wrapMode: Text.Wrap
                                    }

                                    Label {
                                        Layout.fillWidth: true
                                        text: modelData.snippet || ""
                                        font.pixelSize: 11
                                        color: "#6B7280"
                                        wrapMode: Text.Wrap
                                    }
                                }
                            }
                        }
                    }
                }
                }
            }
        }
    }
}
}
}
