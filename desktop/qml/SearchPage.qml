import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Item {
    id: root

    function canSearch() {
        return appBridge.connected && !appBridge.searching && searchInput.text.trim().length > 0
    }

    function formatScore(val, digits) {
        if (val === null || val === undefined) {
            return "N/A"
        }
        return Number(val).toFixed(digits)
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 16
        spacing: 12

        // View header
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 2

            Label {
                text: "Search"
                font.pixelSize: 20
                font.weight: Font.DemiBold
                color: "#111827"
            }

            Label {
                text: "Hybrid vector + keyword search across active documents."
                font.pixelSize: 13
                color: "#4B5563"
                wrapMode: Text.Wrap
                Layout.fillWidth: true
            }
        }

        // Search input row
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            TextField {
                id: searchInput
                Layout.fillWidth: true
                placeholderText: "Search your Source Library…"
                color: "#111827"
                placeholderTextColor: "#6B7280"
                Accessible.name: "Search query input"
                onAccepted: {
                    if (root.canSearch()) {
                        appBridge.searchDocuments(searchInput.text)
                    }
                }
                background: Rectangle {
                    color: "#FFFFFF"
                    border.color: "#D1D5DB"
                    border.width: 1
                    radius: 6
                }
            }

            Button {
                id: searchButton
                text: appBridge.searching ? "Searching…" : "Search"
                enabled: root.canSearch()
                Layout.preferredWidth: 96
                padding: 8
                onClicked: appBridge.searchDocuments(searchInput.text)
                Accessible.name: "Search documents"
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
                id: clearSearchButton
                text: "Clear"
                enabled: !appBridge.searching && (searchInput.text.length > 0 || appBridge.searchResults.length > 0 || appBridge.searchStatus !== "" || appBridge.searchError !== "" || appBridge.searchWarning !== "")
                Layout.preferredWidth: 72
                padding: 8
                onClicked: {
                    appBridge.clearSearch()
                    searchInput.text = ""
                }
                Accessible.name: "Clear search results"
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

        // Degraded retrieval warning banner
        Rectangle {
            id: degradedBanner
            visible: appBridge.searchWarning !== ""
            Layout.fillWidth: true
            implicitHeight: degradedLabel.implicitHeight + 14
            color: "#FEF3C7"
            border.color: "#F59E0B"
            border.width: 1
            radius: 6

            Label {
                id: degradedLabel
                anchors.fill: parent
                anchors.margins: 7
                text: appBridge.searchWarning
                color: "#92400E"
                font.pixelSize: 12
                wrapMode: Text.Wrap
            }
        }

        // Search error banner
        Rectangle {
            id: searchErrorBanner
            visible: appBridge.searchError !== ""
            Layout.fillWidth: true
            implicitHeight: searchErrorLabel.implicitHeight + 14
            color: "#FEE2E2"
            border.color: "#EF4444"
            border.width: 1
            radius: 6

            Label {
                id: searchErrorLabel
                anchors.fill: parent
                anchors.margins: 7
                text: appBridge.searchError
                color: "#991B1B"
                font.pixelSize: 12
                wrapMode: Text.Wrap
            }
        }

        // Retrieval results frame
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

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 8

                    Label {
                        text: appBridge.searchResults.length > 0
                            ? "Results (" + appBridge.searchResults.length + ")"
                            : "Results"
                        font.pixelSize: 14
                        font.weight: Font.DemiBold
                        color: "#111827"
                    }

                    Item { Layout.fillWidth: true }

                    Label {
                        visible: appBridge.searchScoreNote !== "" && appBridge.searchResults.length > 0
                        text: appBridge.searchScoreNote
                        font.pixelSize: 11
                        color: "#6B7280"
                        elide: Text.ElideRight
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    height: 1
                    color: "#E5E7EB"
                }

                // Empty / Loading / Disconnected / Empty-Library states
                Label {
                    visible: appBridge.searchResults.length === 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    verticalAlignment: Text.AlignVCenter
                    horizontalAlignment: Text.AlignHCenter
                    text: !appBridge.connected
                        ? "Start the backend to search your Source Library."
                        : (appBridge.searching
                            ? "Searching active documents…"
                            : (appBridge.searchStatus === "empty_library"
                                ? "Your Source Library is empty.\n\nUpload documents in Source Library to search."
                                : (appBridge.searchStatus === "ok" || appBridge.searchStatus === "degraded"
                                    ? "No matching chunks found for this query."
                                    : "Enter a query to search active documents.")))
                    color: "#6B7280"
                    wrapMode: Text.Wrap
                    font.pixelSize: 13
                }

                // Populated search results
                ListView {
                    id: searchResultsList
                    visible: appBridge.searchResults.length > 0
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    spacing: 8
                    model: appBridge.searchResults

                    delegate: Rectangle {
                        width: searchResultsList.width
                        implicitHeight: resultCol.implicitHeight + 14
                        color: "#F9FAFB"
                        border.color: "#E5E7EB"
                        border.width: 1
                        radius: 6

                        ColumnLayout {
                            id: resultCol
                            anchors.fill: parent
                            anchors.margins: 8
                            spacing: 4

                            RowLayout {
                                Layout.fillWidth: true
                                spacing: 8

                                Label {
                                    text: modelData.filename || "unknown"
                                    font.pixelSize: 13
                                    font.weight: Font.DemiBold
                                    color: "#111827"
                                    elide: Text.ElideRight
                                    Layout.fillWidth: true
                                }

                                Label {
                                    text: "Page: " + (modelData.page_number !== null && modelData.page_number !== undefined ? modelData.page_number : "N/A")
                                          + (modelData.section_title ? " · " + modelData.section_title : "")
                                    font.pixelSize: 11
                                    color: "#4B5563"
                                }

                                Label {
                                    visible: Boolean(modelData.chunk_id)
                                    text: "Chunk: " + modelData.chunk_id
                                    font.pixelSize: 11
                                    color: "#6B7280"
                                }
                            }

                            Label {
                                Layout.fillWidth: true
                                text: modelData.text || ""
                                font.pixelSize: 12
                                color: "#1F2937"
                                wrapMode: Text.Wrap
                            }

                            Label {
                                Layout.fillWidth: true
                                text: "RRF: " + root.formatScore(modelData.rrf_score, 4)
                                      + (modelData.rerank_score !== null && modelData.rerank_score !== undefined
                                          ? " · Rerank (uncalibrated): " + root.formatScore(modelData.rerank_score, 3)
                                          : "")
                                      + (modelData.vector_rank !== null && modelData.vector_rank !== undefined
                                          ? " · Vector #" + modelData.vector_rank
                                          : "")
                                      + (modelData.bm25_rank !== null && modelData.bm25_rank !== undefined
                                          ? " · BM25 #" + modelData.bm25_rank
                                          : "")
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
