// Command line options.
import Foundation

public struct Options: Equatable, Sendable {
    public var server = URL(string: Wire.defaultServer)!
    public var title = ""
    public var microphone = true
    public var system = true
    public var summarize = true
    public var check = false  // only test the connection: no audio, no permissions
    public var testAudio = false  // only test the sound on this Mac: no server, nothing sent

    public var channels: [Channel] {
        (microphone ? [Channel.me] : []) + (system ? [Channel.them] : [])
    }

    public init() {}

    public static let usage = """
        mc-agent: records a call on this Mac and streams it to Meeting Copilot (mc serve).

        Usage: mc-agent [options]
          --title TEXT       meeting title (default: "Звонок <date time>")
          --server URL       agent endpoint (default: \(Wire.defaultServer))
          --no-mic           without the microphone ("я")
          --no-system        without the call's audio ("собеседник")
          --no-summary       no rolling summary (no language model calls)
          --check            only check the connection to the server (records nothing)
          --test-audio       only check the sound on this Mac, without the server: 2 x 6 s
                             of levels, then what each channel delivered (nothing is sent)
          --help             this text

        Ctrl+C ends the call: the server finishes the last phrases and saves the transcript.
        Needs: Microphone, and Screen & System Audio Recording, allowed for your terminal.
        """

    public enum ParseError: Error, Equatable, CustomStringConvertible {
        case help
        case missingValue(String)
        case unknown(String)
        case badServer(String)
        case nothingToRecord

        public var description: String {
            switch self {
            case .help: Options.usage
            case .missingValue(let flag): "\(flag) needs a value"
            case .unknown(let arg): "unknown option \(arg) (see --help)"
            case .badServer(let url): "--server must be a ws:// or wss:// URL, not \(url)"
            case .nothingToRecord: "--no-mic and --no-system together leave nothing to record"
            }
        }
    }

    public static func parse(_ arguments: [String]) throws(ParseError) -> Options {
        var options = Options()
        var rest = arguments[...]
        func value(_ flag: String) throws(ParseError) -> String {
            guard let next = rest.popFirst() else { throw .missingValue(flag) }
            return next
        }
        while let arg = rest.popFirst() {
            switch arg {
            case "--help", "-h": throw .help
            case "--title": options.title = try value(arg)
            case "--server":
                let text = try value(arg)
                guard let url = URL(string: text), ["ws", "wss"].contains(url.scheme ?? ""),
                    url.host != nil
                else { throw .badServer(text) }
                options.server = url
            case "--no-mic": options.microphone = false
            case "--no-system": options.system = false
            case "--no-summary": options.summarize = false
            case "--check": options.check = true
            case "--test-audio": options.testAudio = true
            default: throw .unknown(arg)
            }
        }
        guard !options.channels.isEmpty else { throw .nothingToRecord }
        return options
    }
}
