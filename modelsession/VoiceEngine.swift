//
//  VoiceEngine.swift
//  modelsession
//
//  All the audio for the one-on-one barista chat:
//  - Hears YOU: mic recording with speech-to-text (SFSpeechRecognizer)
//  - Speaks FOR the barista: replies are read out loud (AVSpeechSynthesizer)
//

import AVFoundation
import Foundation
import Observation
import Speech

@Observable
final class VoiceEngine: NSObject, AVSpeechSynthesizerDelegate {

    enum Mode: Equatable {
        case idle
        case listening // you are talking
        case speaking  // the barista is talking
    }

    var mode: Mode = .idle
    var isReady = false
    var liveTranscript = ""
    var audioLevel: Float = 0
    var notice: String?

    /// Fired (on the main actor) when the recognizer finalizes your utterance.
    var onFinalTranscript: ((String) -> Void)?
    /// Fired (on the main actor) when the barista's spoken reply finishes.
    var onBaristaFinishedSpeaking: (() -> Void)?
    /// Fired (on the main actor) when listening times out in silence with no speech heard.
    var onSilenceTimeout: (() -> Void)?

    // Speech-to-text
    private let audioEngine = AVAudioEngine()
    private var recognizer: SFSpeechRecognizer?
    private var speechTask: SFSpeechRecognitionTask?
    private var currentRequest: SFSpeechAudioBufferRecognitionRequest?
    private var silenceTimerTask: Task<Void, Never>?
    private var listenStartTask: Task<Void, Never>?
    private var lastHeard = ""
    private var isAudioSessionConfigured = false

    /// Silence duration after the last spoken word before auto-sending the utterance.
    private static let silenceThreshold: Duration = .milliseconds(1200)

    // Text-to-speech
    private let synthesizer = AVSpeechSynthesizer()
    private var currentUtterance: AVSpeechUtterance?

    override init() {
        super.init()
        synthesizer.delegate = self
    }

    // MARK: - Permissions & audio session

    /// Sets up the audio session and asks for mic + speech permissions.
    /// Safe to call repeatedly — it only does work while not ready.
    func ensureReady() async {
        if isReady {
            do {
                try ensureAudioSessionActive()
            } catch {
                notice = "Audio unavailable: \(error.localizedDescription)"
            }
            return
        }

        do {
            try ensureAudioSessionActive()
        } catch {
            notice = "Audio unavailable: \(error.localizedDescription)"
            return
        }

        async let micGranted: Bool = VoiceEngine.grantMicrophone()
        async let speechGranted: Bool = VoiceEngine.grantSpeech()
        let (mic, speech) = await (micGranted, speechGranted)

        let resolvedRecognizer = Self.resolveRecognizer()
        self.recognizer = resolvedRecognizer

        let hasInput = AVAudioSession.sharedInstance().isInputAvailable
        isReady = mic && speech && (resolvedRecognizer != nil) && hasInput
        guard !isReady else {
            notice = nil
            return
        }

        let reasons = [
            mic ? nil : "Microphone access is off — allow it in Settings for this app.",
            speech ? nil : "Speech recognition is off — allow it in Settings for this app.",
            resolvedRecognizer == nil ? "Speech recognition isn't supported for this locale." : nil,
            hasInput ? nil : "No microphone input device is available."
        ].compactMap { $0 }

        notice = reasons.isEmpty
            ? "Voice recognition is currently unavailable."
            : reasons.joined(separator: " ")
    }

    private var hasRetriedWithFallbackLocale = false

    private static func resolveRecognizer(preferUS: Bool = false) -> SFSpeechRecognizer? {
        let candidates: [Locale] = preferUS
            ? [Locale(identifier: "en-US")]
            : [Locale.current, Locale(identifier: "en-US")]
        for locale in candidates {
            if let r = SFSpeechRecognizer(locale: locale), r.isAvailable {
                return r
            }
        }
        return SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
            ?? SFSpeechRecognizer(locale: Locale.current)
    }

    private func ensureAudioSessionActive() throws {
        let session = AVAudioSession.sharedInstance()
        if !isAudioSessionConfigured {
            try session.setCategory(
                .playAndRecord,
                mode: .default,
                options: [.allowBluetoothHFP, .defaultToSpeaker]
            )
            isAudioSessionConfigured = true
        }
        try session.setActive(true)
    }

    private static func grantMicrophone() async -> Bool {
        await AVAudioApplication.requestRecordPermission()
    }

    private static func grantSpeech() async -> Bool {
        switch SFSpeechRecognizer.authorizationStatus() {
        case .authorized:
            return true
        case .notDetermined:
            let status = await withCheckedContinuation { (continuation: CheckedContinuation<SFSpeechRecognizerAuthorizationStatus, Never>) in
                SFSpeechRecognizer.requestAuthorization { status in
                    continuation.resume(returning: status)
                }
            }
            return status == .authorized
        default:
            return false
        }
    }

    // MARK: - Listening (you -> text)

    func startListening(afterDelay delay: Duration = .zero) {
        listenStartTask?.cancel()
        listenStartTask = nil

        guard isReady, mode != .listening else { return }

        if delay > .zero {
            listenStartTask = Task { @MainActor [weak self] in
                try? await Task.sleep(for: delay)
                guard let self, !Task.isCancelled else { return }
                self.beginListeningNow()
            }
        } else {
            beginListeningNow()
        }
    }

    private func beginListeningNow() {
        guard isReady, mode != .listening else { return }
        if recognizer == nil {
            recognizer = Self.resolveRecognizer()
        }
        guard let recognizer else {
            notice = "Speech recognizer unavailable."
            return
        }

        stopSpeaking()
        teardownListening(cancelTask: true)

        do {
            try ensureAudioSessionActive()
        } catch {
            notice = "Audio session unavailable — \(error.localizedDescription)"
            return
        }

        lastHeard = ""
        liveTranscript = ""
        audioLevel = 0
        notice = nil

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        request.taskHint = .dictation
        if #available(iOS 16.0, *) {
            request.addsPunctuation = true
        }
        currentRequest = request

        do {
            try beginAudioInput(for: request)
        } catch {
            currentRequest = nil
            notice = "Couldn't open the microphone — \(error.localizedDescription)"
            return
        }

        mode = .listening

        speechTask = recognizer.recognitionTask(with: request) { [weak self] result, error in
            Task { @MainActor [weak self] in
                guard let self, self.currentRequest === request else { return }

                if let result {
                    let text = result.bestTranscription.formattedString
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty {
                        self.lastHeard = text
                        self.liveTranscript = text
                        if !result.isFinal {
                            self.scheduleSilenceFinalize(for: request)
                        }
                    }

                    if result.isFinal {
                        self.completeCurrentUtterance(for: request, cancelTask: false)
                        return
                    }
                }

                if let error {
                    let captured = self.lastHeard.trimmingCharacters(in: .whitespacesAndNewlines)
                    if !captured.isEmpty {
                        self.completeCurrentUtterance(for: request, cancelTask: false)
                        return
                    }

                    self.teardownListening(cancelTask: false)

                    if Self.isBenignSilenceOrCancelError(error) {
                        self.onSilenceTimeout?()
                    } else if !self.hasRetriedWithFallbackLocale,
                              recognizer.locale.identifier != "en-US",
                              error.localizedDescription.lowercased().contains("initialize recognizer") {
                        self.hasRetriedWithFallbackLocale = true
                        self.recognizer = Self.resolveRecognizer(preferUS: true)
                        self.startListening(afterDelay: .milliseconds(150))
                    } else {
                        self.notice = "Listening stopped — \(error.localizedDescription)"
                    }
                }
            }
        }
    }

    /// Resets the silence timer each time new words arrive. When the user pauses,
    /// stops audio input and signals `endAudio()` so SFSpeechRecognizer flushes cleanly.
    private func scheduleSilenceFinalize(for request: SFSpeechAudioBufferRecognitionRequest) {
        silenceTimerTask?.cancel()
        silenceTimerTask = Task { @MainActor [weak self] in
            do {
                try await Task.sleep(for: Self.silenceThreshold)
            } catch {
                return
            }
            guard let self, self.currentRequest === request, self.mode == .listening else { return }

            self.stopAudioEngineTap()
            request.endAudio()

            do {
                try await Task.sleep(for: .milliseconds(350))
            } catch {
                return
            }
            guard self.currentRequest === request else { return }
            self.completeCurrentUtterance(for: request, cancelTask: false)
        }
    }

    private func completeCurrentUtterance(for request: SFSpeechAudioBufferRecognitionRequest, cancelTask: Bool) {
        guard currentRequest === request else { return }
        let final = lastHeard.trimmingCharacters(in: .whitespacesAndNewlines)
        teardownListening(cancelTask: cancelTask)
        if !final.isEmpty {
            onFinalTranscript?(final)
        } else {
            onSilenceTimeout?()
        }
    }

    private static func isBenignSilenceOrCancelError(_ error: any Error) -> Bool {
        let ns = error as NSError
        if ns.domain == "kAFAssistantErrorDomain" && [203, 209, 216, 301, 1107, 1110].contains(ns.code) {
            return true
        }
        let lower = ns.localizedDescription.lowercased()
        return lower.contains("no speech") || lower.contains("cancel")
    }

    private func beginAudioInput(for request: SFSpeechAudioBufferRecognitionRequest) throws {
        stopAudioEngineTap()
        audioEngine.reset()

        let input = audioEngine.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else {
            throw NSError(
                domain: "VoiceEngine",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "No microphone input available (check your Mac/Simulator audio input device)."]
            )
        }

        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, _ in
            request.append(buffer)

            let level = Self.rmsLevel(from: buffer)
            Task { @MainActor [weak self] in
                guard let self, self.mode == .listening else { return }
                self.audioLevel = level
            }
        }
        audioEngine.prepare()
        try audioEngine.start()
    }

    private nonisolated static func rmsLevel(from buffer: AVAudioPCMBuffer) -> Float {
        guard let channelData = buffer.floatChannelData?[0] else { return 0 }
        let frameCount = Int(buffer.frameLength)
        guard frameCount > 0 else { return 0 }

        var sum: Float = 0
        for i in 0..<frameCount {
            let sample = channelData[i]
            sum += sample * sample
        }
        let rms = sqrt(sum / Float(frameCount))
        // Map typical speech RMS (~0.005 - 0.15) into 0...1 for UI metering
        return min(max(rms * 8.0, 0), 1)
    }

    private func stopAudioEngineTap() {
        if audioEngine.isRunning {
            audioEngine.stop()
        }
        audioEngine.inputNode.removeTap(onBus: 0)
        audioLevel = 0
    }

    /// Stops listening and returns everything it heard.
    func stopListening() -> String {
        listenStartTask?.cancel()
        listenStartTask = nil
        let captured = lastHeard.trimmingCharacters(in: .whitespacesAndNewlines)
        guard mode == .listening else { return captured }
        teardownListening(cancelTask: true)
        return captured
    }

    private func teardownListening(cancelTask: Bool) {
        silenceTimerTask?.cancel()
        silenceTimerTask = nil

        let requestToClose = currentRequest
        let taskToClose = speechTask
        currentRequest = nil
        speechTask = nil
        liveTranscript = ""
        audioLevel = 0

        stopAudioEngineTap()
        requestToClose?.endAudio()
        if cancelTask {
            taskToClose?.cancel()
        }

        if mode == .listening {
            mode = .idle
        }
    }

    // MARK: - Speaking (barista -> you)

    func speak(_ text: String) {
        listenStartTask?.cancel()
        listenStartTask = nil
        if mode == .listening {
            teardownListening(cancelTask: true)
        }
        stopSpeaking()

        let cleaned = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else {
            mode = .idle
            onBaristaFinishedSpeaking?()
            return
        }

        try? ensureAudioSessionActive()

        let utterance = AVSpeechUtterance(string: cleaned)
        utterance.voice = VoiceEngine.baristaVoice
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate
        utterance.pitchMultiplier = 1.0
        utterance.volume = 1.0

        currentUtterance = utterance
        mode = .speaking
        synthesizer.speak(utterance)
    }

    func stopSpeaking() {
        currentUtterance = nil
        if synthesizer.isSpeaking || synthesizer.isPaused {
            synthesizer.stopSpeaking(at: .immediate)
        }
        if mode == .speaking {
            mode = .idle
        }
    }

    private func finishSpeaking(for utterance: AVSpeechUtterance) {
        guard currentUtterance === utterance else { return }
        currentUtterance = nil
        if mode == .speaking {
            mode = .idle
        }
        // Let the audio output unit settle before reopening the mic input tap.
        Task { @MainActor [weak self] in
            try? await Task.sleep(for: .milliseconds(250))
            guard let self, self.mode == .idle else { return }
            self.onBaristaFinishedSpeaking?()
        }
    }

    /// Indian English voice for the barista — prefers enhanced/premium `en-IN` voices
    /// (e.g. Rishi, Veena) and avoids novelty effects voices.
    private static var baristaVoice: AVSpeechSynthesisVoice? {
        let allVoices = AVSpeechSynthesisVoice.speechVoices().filter { voice in
            if #available(iOS 17.0, *) {
                if voice.voiceTraits.contains(.isNoveltyVoice) {
                    return false
                }
            }
            return true
        }

        let indianVoices = allVoices.filter { $0.language == "en-IN" }
        if let premiumIN = indianVoices.first(where: { $0.quality == .premium || $0.quality == .enhanced }) {
            return premiumIN
        }
        if let anyIN = indianVoices.first ?? AVSpeechSynthesisVoice(language: "en-IN") {
            return anyIN
        }

        let englishVoices = allVoices.filter { $0.language.hasPrefix("en") }
        if let premiumEN = englishVoices.first(where: { $0.quality == .premium || $0.quality == .enhanced }) {
            return premiumEN
        }
        return AVSpeechSynthesisVoice(language: "en-US") ?? englishVoices.first
    }

    // MARK: - AVSpeechSynthesizerDelegate

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        Task { @MainActor [weak self] in
            self?.finishSpeaking(for: utterance)
        }
    }

    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        Task { @MainActor [weak self] in
            guard let self, self.currentUtterance === utterance else { return }
            self.currentUtterance = nil
            if self.mode == .speaking {
                self.mode = .idle
            }
        }
    }
}
