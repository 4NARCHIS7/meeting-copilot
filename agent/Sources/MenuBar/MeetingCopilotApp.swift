// Meeting Copilot on the Mac: a window with the web UI (AppWindow.swift) and an item in the
// menu bar. A call starts and ends with one button in either, the app holds the Microphone
// and Screen & System Audio Recording permissions itself, and it starts the local server
// when none is running. The call is the same one `mc-agent` runs (AgentMac).
import AgentCore
import AppKit
import SwiftUI

@main
struct MeetingCopilotApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @ObservedObject private var recorder = Recorder.shared

    var body: some Scene {
        MenuBarExtra {
            MenuView(recorder: recorder)
        } label: {
            MenuBarLabel(recorder: recorder)
        }
        .menuBarExtraStyle(.window)
        .commands { AppCommands() }
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        MainWindowController.shared.show(address: homePage(server: Settings.server))
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        // Closing the window keeps the menu bar icon, warm local server, and any active call alive.
        false
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            MainWindowController.shared.show()
        }
        return true
    }

    /// Quitting mid-call ends the call properly first, then stops the server this app
    /// started; a server started in a terminal is left alone.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        let recorder = Recorder.shared
        guard recorder.needsTimeToQuit else { return .terminateNow }
        Task {
            await recorder.shutDown()
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
}
