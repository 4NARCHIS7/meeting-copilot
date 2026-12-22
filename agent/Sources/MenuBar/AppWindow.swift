// Native desktop window for Meeting Copilot: hosts a top call control bar bound to
// `Recorder.shared` alongside a `WKWebView` serving the full local web interface, with
// file upload (`NSOpenPanel`), Markdown export download (`NSSavePanel`), JS dialogs,
// external link handoff, and standard macOS menus/shortcuts.
import AgentCore
import AppKit
import SwiftUI
import WebKit

/// The web UI's colours (web/style.css): the bar above the page and the page read as one.
enum Palette {
    static let side = pair(0xF7F6F9, 0x18171B)
    static let ink = pair(0x1D1B20, 0xF1EFF4)
    static let onInk = pair(0xFFFFFF, 0x1D1B20)
    static let me = pair(0x5B97F0, 0x8DB9FF)
    static let them = pair(0xFF9470, 0xFF9B7A)

    private static func pair(_ light: Int, _ dark: Int) -> NSColor {
        NSColor(name: nil) { appearance in
            let rgb = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua ? dark : light
            return NSColor(
                srgbRed: CGFloat(rgb >> 16 & 0xFF) / 255,
                green: CGFloat(rgb >> 8 & 0xFF) / 255,
                blue: CGFloat(rgb & 0xFF) / 255,
                alpha: 1
            )
        }
    }
}

/// The main button, as the web UI draws it.
private struct InkButton: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .fontWeight(.medium)
            .lineLimit(1)
            .foregroundStyle(Color(nsColor: Palette.onInk))
            .padding(.horizontal, 16)
            .padding(.vertical, 7)
            .background(Color(nsColor: Palette.ink), in: RoundedRectangle(cornerRadius: 10))
            .opacity(isEnabled ? (configuration.isPressed ? 0.8 : 1) : 0.45)
    }
}

struct WindowCallBar: View {
    @ObservedObject var recorder: Recorder
    @AppStorage("microphone") private var microphone = true
    @AppStorage("systemAudio") private var systemAudio = true
    @AppStorage("summary") private var summary = true

    private var model: MenuModel { recorder.model }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                HStack(spacing: 6) {
                    Image(systemName: model.symbol)
                        .foregroundStyle(Color(nsColor: model.isRecording ? Palette.them : Palette.ink))
                    Text(model.status(at: recorder.now))
                        .font(.callout.weight(.medium))
                        .monospacedDigit()
                        .lineLimit(1)
                }

                TextField(
                    "Название встречи", text: $recorder.title,
                    prompt: Text("Название встречи (необязательно)")
                )
                .textFieldStyle(.roundedBorder)
                .frame(minWidth: 160, maxWidth: 260)
                .disabled(model.isBusy)

                HStack(spacing: 10) {
                    Toggle("Микрофон", isOn: $microphone)
                    Toggle("Звук звонка", isOn: $systemAudio)
                    Toggle("Сводка", isOn: $summary)
                }
                .toggleStyle(.checkbox)
                .controlSize(.small)
                .disabled(model.isBusy)

                if model.isRecording {
                    HStack(spacing: 10) {
                        if microphone {
                            CompactLevelBar(
                                label: "Я", db: recorder.levels[.me] ?? nil, color: Palette.me)
                        }
                        if systemAudio {
                            CompactLevelBar(
                                label: "Собеседник", db: recorder.levels[.them] ?? nil,
                                color: Palette.them)
                        }
                    }
                }

                Spacer(minLength: 8)

                Button {
                    recorder.press(
                        Recorder.Choice(
                            title: recorder.title,
                            microphone: microphone,
                            system: systemAudio,
                            summary: summary
                        ))
                } label: {
                    Text(model.button)
                }
                .buttonStyle(InkButton())
                .disabled(!model.canPress || (!model.isBusy && !microphone && !systemAudio))
            }

            if !microphone && !systemAudio && !model.isBusy {
                Text("Включите хотя бы один канал записи («Микрофон» или «Звук звонка»).")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            ForEach(model.faultList, id: \.self) { text in
                Message(text: text, symbol: "exclamationmark.triangle.fill", color: .orange)
            }
            if let note = model.note {
                Message(text: note, symbol: "info.circle", color: .secondary)
            }
            if let problem = model.problem {
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Message(text: problem, symbol: "xmark.octagon.fill", color: .red)
                    if let pane = recorder.missing {
                        Button("Открыть настройки") { recorder.openSettings(pane) }
                            .controlSize(.small)
                        if pane == .systemAudio {
                            Button("Перезапустить приложение") { recorder.relaunch() }
                                .controlSize(.small)
                        }
                    }
                }
            }
            if !model.result.isEmpty {
                HStack(spacing: 10) {
                    Text(model.result.joined(separator: " · "))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                    if let id = model.meetingID {
                        Button("Открыть встречу #\(id)") { recorder.openMeeting(id) }
                            .controlSize(.small)
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(Color(nsColor: Palette.side))
        .onChange(of: model.isRecording) { _, recording in
            if recording { MainWindowController.shared.followCall() }
        }
    }
}

private struct CompactLevelBar: View {
    let label: String
    let db: Double?
    let color: NSColor

    var body: some View {
        HStack(spacing: 4) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            ProgressView(value: LevelMeter.fraction(db))
                .progressViewStyle(.linear)
                .tint(db == nil ? .secondary : Color(nsColor: color))
                .frame(width: 48)
        }
    }
}

@MainActor
final class MainWindowController: NSObject, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate,
    WKDownloadDelegate, WKScriptMessageHandler
{
    static let shared = MainWindowController()

    private static let bridgeName = "mcHost"
    /// Tells the window which theme was picked in the page's side panel.
    private static let themeScript = """
        (() => {
          const root = document.documentElement;
          const tell = () =>
            window.webkit.messageHandlers.mcHost.postMessage("theme:" + (root.dataset.theme || ""));
          new MutationObserver(tell).observe(root, { attributes: true, attributeFilter: ["data-theme"] });
          tell();
        })();
        """
    private var window: NSWindow?
    private var webView: WKWebView?
    private var bootTask: Task<Void, Never>?
    private var desiredAddress: String = homePage(server: Settings.server)
    private var showingPlaceholder = true

    func show(address: String? = nil) {
        let win = ensureWindow()
        NSApp.activate(ignoringOtherApps: true)
        win.makeKeyAndOrderFront(nil)
        // Only brought back: the page stays where it was, with its conversation.
        if address == nil && !showingPlaceholder {
            reviveServer()
            return
        }
        navigateOrBoot(to: address ?? desiredAddress)
    }

    /// A call has begun: the page shows it. The window does not come to the front, because
    /// the person is in the call's own app.
    func followCall() {
        guard webView != nil, !showingPlaceholder else { return }
        navigateOrBoot(to: livePage(server: Settings.server))
    }

    @objc func showMainWindow(_ sender: Any?) {
        show()
    }

    @objc func navigateAsk(_ sender: Any?) {
        show(address: askPage(server: Settings.server))
    }

    @objc func navigateLive(_ sender: Any?) {
        show(address: livePage(server: Settings.server))
    }

    @objc func navigateArchive(_ sender: Any?) {
        show(address: archivePage(server: Settings.server))
    }

    @objc func navigateKB(_ sender: Any?) {
        show(address: kbPage(server: Settings.server))
    }

    @objc func openExternalBrowser(_ sender: Any?) {
        Recorder.shared.openInBrowser()
    }

    @objc func reloadContent(_ sender: Any?) {
        if showingPlaceholder {
            navigateOrBoot(to: desiredAddress)
        } else {
            webView?.reload()
        }
    }

    // MARK: Window construction

    private func ensureWindow() -> NSWindow {
        if let window { return window }

        let contentController = WKUserContentController()
        contentController.add(self, name: Self.bridgeName)
        contentController.addUserScript(
            WKUserScript(source: Self.themeScript, injectionTime: .atDocumentEnd, forMainFrameOnly: true))

        let config = WKWebViewConfiguration()
        config.userContentController = contentController
        config.defaultWebpagePreferences.allowsContentJavaScript = true

        let web = WKWebView(frame: .zero, configuration: config)
        web.navigationDelegate = self
        web.uiDelegate = self
        web.allowsBackForwardNavigationGestures = true
        web.translatesAutoresizingMaskIntoConstraints = false
        self.webView = web

        let header = NSHostingView(rootView: WindowCallBar(recorder: Recorder.shared))
        header.sizingOptions = [.intrinsicContentSize]
        header.translatesAutoresizingMaskIntoConstraints = false
        header.setContentHuggingPriority(.required, for: .vertical)
        header.setContentCompressionResistancePriority(.required, for: .vertical)

        let divider = NSBox()
        divider.boxType = .separator
        divider.translatesAutoresizingMaskIntoConstraints = false

        let container = NSView(frame: NSRect(x: 0, y: 0, width: 1240, height: 820))
        container.addSubview(header)
        container.addSubview(divider)
        container.addSubview(web)

        NSLayoutConstraint.activate([
            header.topAnchor.constraint(equalTo: container.topAnchor),
            header.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            header.trailingAnchor.constraint(equalTo: container.trailingAnchor),

            divider.topAnchor.constraint(equalTo: header.bottomAnchor),
            divider.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            divider.trailingAnchor.constraint(equalTo: container.trailingAnchor),

            web.topAnchor.constraint(equalTo: divider.bottomAnchor),
            web.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            web.bottomAnchor.constraint(equalTo: container.bottomAnchor),
        ])

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1240, height: 820),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.title = "Meeting Copilot"
        win.minSize = NSSize(width: 900, height: 600)
        win.titlebarAppearsTransparent = true
        win.backgroundColor = Palette.side
        win.contentView = container
        win.isReleasedWhenClosed = false
        win.delegate = self
        win.center()
        win.setFrameAutosaveName("MeetingCopilotMainWindow")
        win.initialFirstResponder = web  // typing goes to the page, not to the call's title

        self.window = win
        return win
    }

    // MARK: Server startup & SPA navigation

    private func navigateOrBoot(to address: String) {
        desiredAddress = address
        guard let webView, let targetURL = URL(string: address) else { return }

        if !showingPlaceholder, let current = webView.url, isSameOriginPage(current, targetURL) {
            if let fragment = targetURL.fragment {
                let encoded =
                    (try? JSONSerialization.data(withJSONObject: ["#" + fragment]))
                    .flatMap { String(data: $0, encoding: .utf8) } ?? "[\"#/live\"]"
                webView.evaluateJavaScript("window.location.hash = \(encoded)[0];", completionHandler: nil)
            } else {
                webView.load(URLRequest(url: targetURL))
            }
            reviveServer()
            return
        }

        bootTask?.cancel()
        bootTask = Task { @MainActor in
            if await Recorder.shared.isServerUp() {
                guard !Task.isCancelled else { return }
                loadAppURL(targetURL)
                return
            }

            showPlaceholderHTML(
                title: "Запускаю локальный сервер Meeting Copilot…",
                detail: "Поднимаю локальную базу знаний и интерфейс. Обычно это занимает 1–3 секунды.",
                isError: false
            )

            do {
                try await Recorder.shared.ensureServerUp()
                guard !Task.isCancelled else { return }
                if let finalURL = URL(string: desiredAddress) {
                    loadAppURL(finalURL)
                }
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                showPlaceholderHTML(
                    title: "Не удалось запустить локальный сервер",
                    detail: "\(error)",
                    isError: true
                )
            }
        }
    }

    /// Starts the server again if it is gone while the page is open. The page says by itself
    /// that the connection is lost and goes on when it is back, so it is not replaced. Not
    /// during a call: then the server is there, only possibly slow to answer.
    private func reviveServer() {
        guard !Recorder.shared.model.isBusy else { return }
        Task { try? await Recorder.shared.ensureServerUp() }
    }

    private func loadAppURL(_ url: URL) {
        showingPlaceholder = false
        webView?.load(URLRequest(url: url))
    }

    private func isSameOriginPage(_ a: URL, _ b: URL) -> Bool {
        a.scheme == b.scheme && a.host == b.host && a.port == b.port
            && (a.path.isEmpty ? "/" : a.path) == (b.path.isEmpty ? "/" : b.path)
    }

    private func isLocalServerURL(_ url: URL) -> Bool {
        guard let serverBase = URL(string: livePage(server: Settings.server)) else { return false }
        let portA = url.port ?? (url.scheme == "https" ? 443 : 80)
        let portB = serverBase.port ?? (serverBase.scheme == "https" ? 443 : 80)
        return url.host?.lowercased() == serverBase.host?.lowercased() && portA == portB
    }

    private func showPlaceholderHTML(title: String, detail: String, isError: Bool) {
        showingPlaceholder = true
        let escapedTitle = Self.escapeHTML(title)
        let escapedDetail = Self.escapeHTML(detail)
        let actionHTML =
            isError
            ? """
            <button onclick="window.webkit.messageHandlers.mcHost.postMessage('retry')">Повторить запуск</button>
            """
            : """
            <div class="spinner"></div>
            """
        let html = """
            <!doctype html>
            <html lang="ru">
            <head>
            <meta charset="utf-8">
            <style>
              :root { color-scheme: light dark; }
              body {
                margin: 0; height: 100vh; display: flex; align-items: center; justify-content: center;
                font: 14px/1.5 -apple-system, BlinkMacSystemFont, sans-serif;
                background: light-dark(#ffffff, #1f1e22); color: light-dark(#1d1b20, #efedf1);
              }
              .card {
                max-width: 520px; padding: 28px 32px; text-align: center;
              }
              h2 { margin: 0 0 10px; font-size: 17px; font-weight: 600; }
              p { margin: 0 0 18px; opacity: 0.78; word-break: break-word; }
              .spinner {
                width: 22px; height: 22px; margin: 0 auto; border-radius: 50%;
                border: 2.5px solid rgba(128,128,128,0.25); border-top-color: light-dark(#ff9470, #ff9b7a);
                animation: spin 0.8s linear infinite;
              }
              @keyframes spin { to { transform: rotate(360deg); } }
              button {
                padding: 9px 16px; border-radius: 10px; border: none; cursor: pointer;
                font: inherit; font-weight: 500;
                background: light-dark(#1d1b20, #f1eff4); color: light-dark(#ffffff, #1d1b20);
              }
            </style>
            </head>
            <body>
              <div class="card">
                <h2>\(escapedTitle)</h2>
                <p>\(escapedDetail)</p>
                \(actionHTML)
              </div>
            </body>
            </html>
            """
        webView?.loadHTMLString(html, baseURL: nil)
    }

    private static func escapeHTML(_ text: String) -> String {
        text
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
    }

    // MARK: WKScriptMessageHandler

    func userContentController(
        _ userContentController: WKUserContentController, didReceive message: WKScriptMessage
    ) {
        guard message.name == Self.bridgeName, let text = message.body as? String else { return }
        switch text {
        case "retry": navigateOrBoot(to: desiredAddress)
        case "theme:light": window?.appearance = NSAppearance(named: .aqua)
        case "theme:dark": window?.appearance = NSAppearance(named: .darkAqua)
        case "theme:": window?.appearance = nil  // as the system
        default: break
        }
    }

    // MARK: WKNavigationDelegate

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.allow)
            return
        }
        if navigationAction.shouldPerformDownload {
            decisionHandler(.download)
            return
        }
        let scheme = url.scheme?.lowercased() ?? ""
        if scheme == "about" || scheme == "blob" || scheme == "data" {
            decisionHandler(.allow)
            return
        }
        if (scheme == "http" || scheme == "https") && !isLocalServerURL(url) {
            NSWorkspace.shared.open(url)
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse,
        decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void
    ) {
        if !navigationResponse.canShowMIMEType {
            decisionHandler(.download)
            return
        }
        decisionHandler(.allow)
    }

    func webView(
        _ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload
    ) {
        download.delegate = self
    }

    func webView(
        _ webView: WKWebView, navigationResponse: WKNavigationResponse, didBecome download: WKDownload
    ) {
        download.delegate = self
    }

    /// The page did not load, for example because the server is gone: say so, with a button
    /// that starts it, instead of leaving an empty window.
    func webView(
        _ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error
    ) {
        let failure = error as NSError
        // Other domains: a load this window itself turned into a download or a browser tab.
        guard failure.domain == NSURLErrorDomain, failure.code != NSURLErrorCancelled,
            let url = failure.userInfo[NSURLErrorFailingURLErrorKey] as? URL, isLocalServerURL(url)
        else { return }
        desiredAddress = url.absoluteString
        showPlaceholderHTML(
            title: "Страница не открылась", detail: failure.localizedDescription, isError: true)
    }

    /// macOS ended the page's process (it does so when memory runs short): open it again.
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        let address = webView.url.flatMap { isLocalServerURL($0) ? $0.absoluteString : nil }
        showingPlaceholder = true  // nothing is on the screen, so load the page in full
        navigateOrBoot(to: address ?? desiredAddress)
    }

    // MARK: WKUIDelegate (target="_blank", <input type="file">, confirm/alert)

    func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        if let url = navigationAction.request.url {
            if isLocalServerURL(url) {
                webView.load(navigationAction.request)
            } else {
                NSWorkspace.shared.open(url)
            }
        }
        return nil
    }

    func webView(
        _ webView: WKWebView,
        runOpenPanelWith parameters: WKOpenPanelParameters,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping ([URL]?) -> Void
    ) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.canChooseFiles = true
        panel.prompt = "Выбрать"
        if let window {
            panel.beginSheetModal(for: window) { response in
                completionHandler(response == .OK ? panel.urls : nil)
            }
        } else {
            let response = panel.runModal()
            completionHandler(response == .OK ? panel.urls : nil)
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = "Meeting Copilot"
        alert.informativeText = message
        alert.addButton(withTitle: "ОК")
        if let window {
            alert.beginSheetModal(for: window) { _ in completionHandler() }
        } else {
            alert.runModal()
            completionHandler()
        }
    }

    func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        let alert = NSAlert()
        alert.messageText = "Подтверждение"
        alert.informativeText = message
        alert.addButton(withTitle: "ОК")
        alert.addButton(withTitle: "Отмена")
        if let window {
            alert.beginSheetModal(for: window) { response in
                completionHandler(response == .alertFirstButtonReturn)
            }
        } else {
            let response = alert.runModal()
            completionHandler(response == .alertFirstButtonReturn)
        }
    }

    // MARK: WKDownloadDelegate (Obsidian Markdown export & attachments)

    func download(
        _ download: WKDownload,
        decideDestinationUsing response: URLResponse,
        suggestedFilename: String,
        completionHandler: @escaping (URL?) -> Void
    ) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename.isEmpty ? "meeting.md" : suggestedFilename
        panel.canCreateDirectories = true
        panel.prompt = "Сохранить"
        let choose: (NSApplication.ModalResponse) -> Void = { result in
            guard result == .OK, let url = panel.url else {
                completionHandler(nil)
                return
            }
            try? FileManager.default.removeItem(at: url)
            completionHandler(url)
        }
        if let window {
            panel.beginSheetModal(for: window, completionHandler: choose)
        } else {
            choose(panel.runModal())
        }
    }

    func download(_ download: WKDownload, didFailWithError error: Error, resumeData: Data?) {
        let failure = error as NSError
        if failure.domain == NSURLErrorDomain, failure.code == NSURLErrorCancelled { return }  // «Отменить»
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Не удалось сохранить файл"
        alert.informativeText = error.localizedDescription
        alert.addButton(withTitle: "ОК")
        if let window {
            alert.beginSheetModal(for: window, completionHandler: nil)
        } else {
            alert.runModal()
        }
    }
}

@MainActor
enum MainMenu {
    static func install() {
        let bar = NSMenu()
        let controller = MainWindowController.shared

        // 1. Application menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(
            withTitle: "О программе Meeting Copilot",
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Скрыть Meeting Copilot",
            action: #selector(NSApplication.hide(_:)),
            keyEquivalent: "h"
        )
        let hideOthers = appMenu.addItem(
            withTitle: "Скрыть остальные",
            action: #selector(NSApplication.hideOtherApplications(_:)),
            keyEquivalent: "h"
        )
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(
            withTitle: "Показать все",
            action: #selector(NSApplication.unhideAllApplications(_:)),
            keyEquivalent: ""
        )
        appMenu.addItem(.separator())
        appMenu.addItem(
            withTitle: "Выйти из Meeting Copilot",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q"
        )
        appItem.submenu = appMenu
        bar.addItem(appItem)

        // 2. File menu
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "Файл")
        let openWindow = NSMenuItem(
            title: "Открыть главное окно",
            action: #selector(MainWindowController.showMainWindow(_:)),
            keyEquivalent: "o"
        )
        openWindow.target = controller
        fileMenu.addItem(openWindow)

        let openBrowser = NSMenuItem(
            title: "Открыть в браузере",
            action: #selector(MainWindowController.openExternalBrowser(_:)),
            keyEquivalent: "B"
        )
        openBrowser.keyEquivalentModifierMask = [.command, .shift]
        openBrowser.target = controller
        fileMenu.addItem(openBrowser)

        fileMenu.addItem(.separator())
        fileMenu.addItem(
            withTitle: "Закрыть окно",
            action: #selector(NSWindow.performClose(_:)),
            keyEquivalent: "w"
        )
        fileItem.submenu = fileMenu
        bar.addItem(fileItem)

        // 3. Edit menu (enables Cmd+C/V/X/A/Z inside WKWebView and SwiftUI TextFields)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Правка")
        editMenu.addItem(withTitle: "Отменить", action: Selector(("undo:")), keyEquivalent: "z")
        let redo = editMenu.addItem(
            withTitle: "Повторить", action: Selector(("redo:")), keyEquivalent: "Z"
        )
        redo.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Вырезать", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(withTitle: "Копировать", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Вставить", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        editMenu.addItem(
            withTitle: "Выбрать всё", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"
        )
        editItem.submenu = editMenu
        bar.addItem(editItem)

        // 4. Navigation / View menu
        let navItem = NSMenuItem()
        let navMenu = NSMenu(title: "Переход")
        let tabAsk = NSMenuItem(
            title: "Вопрос", action: #selector(MainWindowController.navigateAsk(_:)), keyEquivalent: "1"
        )
        tabAsk.target = controller
        navMenu.addItem(tabAsk)

        let tabLive = NSMenuItem(
            title: "Звонок", action: #selector(MainWindowController.navigateLive(_:)), keyEquivalent: "2"
        )
        tabLive.target = controller
        navMenu.addItem(tabLive)

        let tabArchive = NSMenuItem(
            title: "Архив",
            action: #selector(MainWindowController.navigateArchive(_:)),
            keyEquivalent: "3"
        )
        tabArchive.target = controller
        navMenu.addItem(tabArchive)

        let tabKB = NSMenuItem(
            title: "База знаний",
            action: #selector(MainWindowController.navigateKB(_:)),
            keyEquivalent: "4"
        )
        tabKB.target = controller
        navMenu.addItem(tabKB)

        navMenu.addItem(.separator())
        let reload = NSMenuItem(
            title: "Обновить",
            action: #selector(MainWindowController.reloadContent(_:)),
            keyEquivalent: "r"
        )
        reload.target = controller
        navMenu.addItem(reload)
        navItem.submenu = navMenu
        bar.addItem(navItem)

        // 5. Window menu
        let windowItem = NSMenuItem()
        let windowMenu = NSMenu(title: "Окно")
        windowMenu.addItem(
            withTitle: "Свернуть", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m"
        )
        windowMenu.addItem(
            withTitle: "Изменить масштаб", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: ""
        )
        windowMenu.addItem(.separator())
        windowMenu.addItem(
            withTitle: "Все окна — на передний план",
            action: #selector(NSApplication.arrangeInFront(_:)),
            keyEquivalent: ""
        )
        windowItem.submenu = windowMenu
        bar.addItem(windowItem)
        NSApp.windowsMenu = windowMenu

        NSApp.mainMenu = bar
    }
}
