//
//  ProlongedSpeechView.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation
import SwiftUI
import FoundationModels

// MARK: - Core Data Models

struct ProlongedPromptItem: Identifiable, Codable, Equatable {
    var id = UUID()
    let targetSound: String      // e.g. "S", "M", "W", "R", "L"
    let cleanText: String        // e.g. "Sun", "Good morning friend" -> sent to aligner
    let prolongedText: String    // e.g. "Sssssun", "Ggood mmoorrning friieend" -> shown in UI
    let targetStretchMs: Int     // e.g. 600ms minimum hold on the target phoneme

    enum CodingKeys: String, CodingKey {
        case targetSound
        case cleanText
        case prolongedText
        case targetStretchMs
    }
}

enum PromptLevel: String, CaseIterable, Identifiable {
    case words = "Words"
    case sentences = "Sentences"
    case paragraphs = "Paragraphs"

    var id: String { rawValue }
}

enum PromptSource: String, CaseIterable, Identifiable {
    case onDevice = "On-Device AI"
    case backend = "Backend API"

    var id: String { rawValue }
}

enum SoundGroup: String, CaseIterable, Identifiable {
    case fricatives = "Fricatives"
    case nasals = "Nasals"
    case approximants = "Approximants / Glides"
    case openVowels = "Open Vowels"

    var id: String { rawValue }

    var therapyNote: String {
        switch self {
        case .fricatives:
            return "Continuous airflow sounds — easy to hold smoothly."
        case .nasals:
            return "Voiced nasal resonance — stretch gently without tension."
        case .approximants:
            return "Smooth glides & liquids — hold the onset before the vowel."
        case .openVowels:
            return "Stretch the vowel itself (after hard plosives like p, b, t, k, stretch the vowel right after, e.g. Paaass)."
        }
    }
}

struct ContinuantSound: Identifiable, Hashable {
    let id: String          // Query code, e.g. "S", "SH", "AH"
    let displayCode: String // Short label, e.g. "S", "Sh"
    let ipa: String         // e.g. "/s/"
    let example: String     // e.g. "Sssun"
    let group: SoundGroup
    let prefixes: [String]  // Leading graphemes to match in words
    let isVowel: Bool

    static let allSounds: [ContinuantSound] = [
        // Fricatives
        ContinuantSound(id: "S", displayCode: "S", ipa: "/s/", example: "Sssun", group: .fricatives, prefixes: ["s"], isVowel: false),
        ContinuantSound(id: "SH", displayCode: "Sh", ipa: "/ʃ/", example: "Shhhoes", group: .fricatives, prefixes: ["sh"], isVowel: false),
        ContinuantSound(id: "F", displayCode: "F", ipa: "/f/", example: "Ffflow", group: .fricatives, prefixes: ["f", "ph"], isVowel: false),
        ContinuantSound(id: "V", displayCode: "V", ipa: "/v/", example: "Vvvoice", group: .fricatives, prefixes: ["v"], isVowel: false),
        ContinuantSound(id: "Z", displayCode: "Z", ipa: "/z/", example: "Zzzoom", group: .fricatives, prefixes: ["z"], isVowel: false),

        // Nasals
        ContinuantSound(id: "M", displayCode: "M", ipa: "/m/", example: "Mmmorning", group: .nasals, prefixes: ["m"], isVowel: false),
        ContinuantSound(id: "N", displayCode: "N", ipa: "/n/", example: "Nnnature", group: .nasals, prefixes: ["n"], isVowel: false),

        // Approximants / Glides
        ContinuantSound(id: "W", displayCode: "W", ipa: "/w/", example: "Wwwater", group: .approximants, prefixes: ["w"], isVowel: false),
        ContinuantSound(id: "L", displayCode: "L", ipa: "/l/", example: "Lllight", group: .approximants, prefixes: ["l"], isVowel: false),
        ContinuantSound(id: "R", displayCode: "R", ipa: "/r/", example: "Rrrain", group: .approximants, prefixes: ["r"], isVowel: false),

        // Open Vowels
        ContinuantSound(id: "AH", displayCode: "Ah", ipa: "/ɑ/", example: "Paaass", group: .openVowels, prefixes: ["a", "o"], isVowel: true),
        ContinuantSound(id: "OH", displayCode: "Oh", ipa: "/oʊ/", example: "Ooopenn", group: .openVowels, prefixes: ["o", "oa"], isVowel: true),
        ContinuantSound(id: "EE", displayCode: "Ee", ipa: "/iː/", example: "Eeeasy", group: .openVowels, prefixes: ["ea", "ee", "e"], isVowel: true)
    ]

    static func sounds(in group: SoundGroup) -> [ContinuantSound] {
        allSounds.filter { $0.group == group }
    }
}

// MARK: - On-Device @Generable Schema

@Generable
struct GeneratedProlongedPrompt {
    @Guide(description: "The target sound code from the requested list, e.g. S, SH, M, W, R, L, AH, OH, EE.")
    var targetSound: String

    @Guide(description: "Natural, clean English word, sentence, or short paragraph rich in the target sound, with normal spelling and no repeated letters.")
    var cleanText: String

    @Guide(description: "The same text with the target continuant consonant or open vowel stretched by repeating that letter 3 times (e.g. Sssun, Mmmorning, Ooopenn). Never stretch hard plosives p, b, t, k, d, g; stretch the vowel right after them instead (e.g. Paaass, Breeeathe).")
    var prolongedText: String
}

@Generable
struct GeneratedProlongedBatch {
    @Guide(description: "List of 4 speech therapy prolongation practice items matching the requested level and target sounds.")
    var items: [GeneratedProlongedPrompt]
}

// MARK: - Swift Prolongation Helper

enum ProlongationFormatter {
    private static let hardPlosives: Set<Character> = ["p", "b", "t", "d", "k", "g", "c", "q"]
    private static let vowels: Set<Character> = ["a", "e", "i", "o", "u"]

    /// Ensures `prolongedText` has visible continuant/vowel stretching if the model returned unmodified text,
    /// while never stretching hard plosives (stretching the vowel immediately after them instead).
    static func ensureProlonged(cleanText: String, modelProlongedText: String, targetSounds: [ContinuantSound]) -> String {
        let trimmedModel = modelProlongedText.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedModel.isEmpty, trimmedModel.lowercased() != cleanText.lowercased() {
            return trimmedModel
        }
        return prolong(cleanText, targetSounds: targetSounds)
    }

    static func prolong(_ text: String, targetSounds: [ContinuantSound], repeatCount: Int = 3) -> String {
        let tokens = text.split(separator: " ", omittingEmptySubsequences: false)
        let transformed = tokens.map { token -> String in
            let word = String(token)
            return prolongWord(word, targetSounds: targetSounds, repeatCount: repeatCount)
        }
        return transformed.joined(separator: " ")
    }

    private static func prolongWord(_ word: String, targetSounds: [ContinuantSound], repeatCount: Int) -> String {
        guard let firstAlphaIdx = word.firstIndex(where: { $0.isLetter }) else { return word }

        let leadingPunct = String(word[..<firstAlphaIdx])
        let body = String(word[firstAlphaIdx...])
        let lowerBody = body.lowercased()

        // 1. Check multi-character and single-character continuant prefixes (e.g. "sh", "ph", "s", "m", "w")
        let sortedPrefixes = targetSounds
            .flatMap { sound in sound.prefixes.map { (prefix: $0, isVowel: sound.isVowel) } }
            .sorted { $0.prefix.count > $1.prefix.count }

        for entry in sortedPrefixes where !entry.isVowel {
            if lowerBody.hasPrefix(entry.prefix) {
                let prefixEnd = body.index(body.startIndex, offsetBy: entry.prefix.count)
                let matched = String(body[..<prefixEnd])
                let rest = String(body[prefixEnd...])
                let stretchUnit = matched.lowercased()
                let stretched = matched + String(repeating: stretchUnit, count: max(1, repeatCount - 1))
                return leadingPunct + stretched + rest
            }
        }

        // 2. If word starts with a hard plosive, never stretch the plosive—stretch the vowel right after it
        if let firstChar = lowerBody.first, hardPlosives.contains(firstChar) {
            if let vowelIdx = body.firstIndex(where: { vowels.contains(Character($0.lowercased())) }) {
                let beforeVowel = String(body[..<vowelIdx])
                let vowelChar = body[vowelIdx]
                let afterVowelIdx = body.index(after: vowelIdx)
                let afterVowel = String(body[afterVowelIdx...])
                let stretchedVowel = String(vowelChar) + String(repeating: vowelChar.lowercased(), count: max(1, repeatCount - 1))
                return leadingPunct + beforeVowel + stretchedVowel + afterVowel
            }
            return word
        }

        // 3. Open vowel at start of word
        if let firstChar = lowerBody.first, vowels.contains(firstChar), targetSounds.contains(where: { $0.isVowel }) {
            let first = String(body.prefix(1))
            let rest = String(body.dropFirst())
            let stretched = first + String(repeating: first.lowercased(), count: max(1, repeatCount - 1))
            return leadingPunct + stretched + rest
        }

        return word
    }
}

// MARK: - ViewModel

@Observable
final class ProlongedSpeechViewModel {
    var selectedSoundIDs: Set<String> = ["S", "M", "W"]
    var selectedLevel: PromptLevel = .words
    var selectedSource: PromptSource = .onDevice
    var targetStretchMs: Int = 600
    var backendBaseURL: String = "https://api.example.com"

    var prompts: [ProlongedPromptItem] = []
    var isGenerating: Bool = false
    var errorMessage: String?

    var selectedSounds: [ContinuantSound] {
        ContinuantSound.allSounds.filter { selectedSoundIDs.contains($0.id) }
    }

    var modelAvailability: SystemLanguageModel.Availability {
        SystemLanguageModel.default.availability
    }

    func toggleSound(_ sound: ContinuantSound) {
        if selectedSoundIDs.contains(sound.id) {
            if selectedSoundIDs.count > 1 {
                selectedSoundIDs.remove(sound.id)
            }
        } else {
            selectedSoundIDs.insert(sound.id)
        }
    }

    func selectGroup(_ group: SoundGroup) {
        for sound in ContinuantSound.sounds(in: group) {
            selectedSoundIDs.insert(sound.id)
        }
    }

    func generatePrompts() async {
        guard !selectedSounds.isEmpty, !isGenerating else { return }

        isGenerating = true
        errorMessage = nil

        do {
            switch selectedSource {
            case .onDevice:
                prompts = try await generateOnDevice()
            case .backend:
                prompts = try await fetchFromBackend()
            }
        } catch {
            errorMessage = Self.describeError(error)
        }

        isGenerating = false
    }

    private func generateOnDevice() async throws -> [ProlongedPromptItem] {
        let soundDescriptions = selectedSounds
            .map { "\($0.displayCode) (\($0.ipa), e.g. \($0.example))" }
            .joined(separator: ", ")

        let instructions = """
        You are a speech-language pathology prompt generator for prolongation therapy.
        Generate speech practice items rich in physically stretchable continuant sounds:
        - Fricatives (/s/, /ʃ/, /f/, /v/, /z/)
        - Nasals (/m/, /n/)
        - Approximants / Glides (/w/, /l/, /r/)
        - Open Vowels (/ɑ/, /oʊ/, /iː/)
        Never stretch hard plosives (p, b, t, k, d, g); stretch the vowel right after them instead (e.g. Paaass, Breeeathe).
        """

        let levelGuidance: String
        switch selectedLevel {
        case .words:
            levelGuidance = "Each item's cleanText should be a single clear everyday word starting with or rich in the target sound."
        case .sentences:
            levelGuidance = "Each item's cleanText should be a natural 5-to-8 word sentence rich in the target sound."
        case .paragraphs:
            levelGuidance = "Each item's cleanText should be a short 2-to-3 sentence paragraph rich in the target sound."
        }

        let prompt = """
        Generate 4 \(selectedLevel.rawValue) items focusing on these target sounds: \(soundDescriptions).
        \(levelGuidance)
        For each item, return targetSound, cleanText (normal spelling for speech alignment), and prolongedText (with the target continuant or open vowel stretched for visual reading).
        """

        let session = LanguageModelSession(instructions: instructions)
        let response = try await session.respond(to: prompt, generating: GeneratedProlongedBatch.self)

        return response.content.items.map { generated in
            let prolonged = ProlongationFormatter.ensureProlonged(
                cleanText: generated.cleanText,
                modelProlongedText: generated.prolongedText,
                targetSounds: selectedSounds
            )
            return ProlongedPromptItem(
                targetSound: generated.targetSound,
                cleanText: generated.cleanText,
                prolongedText: prolonged,
                targetStretchMs: targetStretchMs
            )
        }
    }

    private func fetchFromBackend() async throws -> [ProlongedPromptItem] {
        let trimmedBase = backendBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var components = URLComponents(string: trimmedBase) else {
            throw URLError(.badURL)
        }

        let basePath = components.path.hasSuffix("/") ? String(components.path.dropLast()) : components.path
        components.path = basePath + "/prolonged/prompts"
        components.queryItems = [
            URLQueryItem(name: "level", value: selectedLevel.rawValue),
            URLQueryItem(name: "sounds", value: selectedSounds.map(\.id).joined(separator: ","))
        ]

        guard let url = components.url else {
            throw URLError(.badURL)
        }

        let (data, response) = try await URLSession.shared.data(from: url)
        guard let httpResponse = response as? HTTPURLResponse, (200...299).contains(httpResponse.statusCode) else {
            throw URLError(.badServerResponse)
        }

        let decoder = JSONDecoder()
        if let items = try? decoder.decode([ProlongedPromptItem].self, from: data) {
            return items
        }

        struct WrappedResponse: Decodable {
            let prompts: [ProlongedPromptItem]?
            let items: [ProlongedPromptItem]?
        }
        let wrapped = try decoder.decode(WrappedResponse.self, from: data)
        return wrapped.prompts ?? wrapped.items ?? []
    }

    private static func describeError(_ error: any Error) -> String {
        if let genError = error as? LanguageModelSession.GenerationError {
            switch genError {
            case .assetsUnavailable:
                return "On-device Apple Intelligence model is unavailable on this device/simulator."
            case .guardrailViolation(let ctx):
                return "Guardrail violation: \(ctx.debugDescription)"
            case .decodingFailure(let ctx):
                return "Structured output decoding failed: \(ctx.debugDescription)"
            case .rateLimited:
                return "Rate limited — please wait a moment and try again."
            case .concurrentRequests:
                return "Another generation is already in progress."
            default:
                return genError.localizedDescription
            }
        }
        return error.localizedDescription
    }
}

// MARK: - View

struct ProlongedSpeechView: View {
    @State private var viewModel = ProlongedSpeechViewModel()

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 20) {
                    sourceAndLevelSection
                    soundGroupsSection
                    generateButtonSection
                    resultsSection
                }
                .padding(16)
            }
            .background(Color(.systemGroupedBackground))
            .navigationTitle("Prolonged Speech")
            .navigationBarTitleDisplayMode(.inline)
        }
    }

    private var sourceAndLevelSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("GENERATION SETTINGS")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            Picker("Level", selection: $viewModel.selectedLevel) {
                ForEach(PromptLevel.allCases) { level in
                    Text(level.rawValue).tag(level)
                }
            }
            .pickerStyle(.segmented)

            Picker("Source", selection: $viewModel.selectedSource) {
                ForEach(PromptSource.allCases) { source in
                    Text(source.rawValue).tag(source)
                }
            }
            .pickerStyle(.segmented)

            if viewModel.selectedSource == .backend {
                VStack(alignment: .leading, spacing: 4) {
                    TextField("Backend Base URL", text: $viewModel.backendBaseURL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .keyboardType(.URL)
                        .padding(10)
                        .background(
                            RoundedRectangle(cornerRadius: 10, style: .continuous)
                                .fill(Color(.secondarySystemGroupedBackground))
                        )

                    Text("GET /prolonged/prompts?level=\(viewModel.selectedLevel.rawValue)&sounds=\(viewModel.selectedSounds.map(\.id).joined(separator: ","))")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                }
            } else if case .unavailable = viewModel.modelAvailability {
                HStack(spacing: 8) {
                    Image(systemName: "info.circle.fill")
                        .foregroundStyle(.orange)
                    Text("Apple Intelligence isn't active on this device/simulator. Run on an Apple Intelligence-enabled device for on-device @Generable output.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                .padding(10)
                .background(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(Color.orange.opacity(0.12))
                )
            }

            HStack {
                Text("Target Stretch Hold")
                    .font(.subheadline)
                Spacer()
                Stepper("\(viewModel.targetStretchMs) ms", value: $viewModel.targetStretchMs, in: 300...1500, step: 100)
                    .fixedSize()
            }
        }
        .padding(14)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(Color(.systemBackground))
        )
    }

    private var soundGroupsSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text("MAJOR SOUND GROUPS")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(viewModel.selectedSoundIDs.count) selected")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            ForEach(SoundGroup.allCases) { group in
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text(group.rawValue)
                            .font(.subheadline.weight(.semibold))
                        Spacer()
                        Button("Select All") {
                            viewModel.selectGroup(group)
                        }
                        .font(.caption)
                    }

                    Text(group.therapyNote)
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 84), spacing: 8)], spacing: 8) {
                        ForEach(ContinuantSound.sounds(in: group)) { sound in
                            let isSelected = viewModel.selectedSoundIDs.contains(sound.id)
                            Button {
                                viewModel.toggleSound(sound)
                            } label: {
                                VStack(spacing: 2) {
                                    HStack(spacing: 4) {
                                        Text(sound.displayCode)
                                            .font(.subheadline.weight(.bold))
                                        Text(sound.ipa)
                                            .font(.caption)
                                            .opacity(0.8)
                                    }
                                    Text(sound.example)
                                        .font(.caption2)
                                        .opacity(0.75)
                                }
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                                .padding(.horizontal, 6)
                                .foregroundStyle(isSelected ? .white : .primary)
                                .background(
                                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                                        .fill(isSelected ? Color.indigo : Color(.secondarySystemGroupedBackground))
                                )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(Color(.systemBackground))
                )
            }
        }
    }

    private var generateButtonSection: some View {
        VStack(spacing: 8) {
            Button {
                Task {
                    await viewModel.generatePrompts()
                }
            } label: {
                HStack(spacing: 8) {
                    if viewModel.isGenerating {
                        ProgressView()
                            .tint(.white)
                    } else {
                        Image(systemName: "waveform.and.mic")
                    }
                    Text(viewModel.isGenerating ? "Generating Prompts..." : "Generate \(viewModel.selectedLevel.rawValue)")
                        .fontWeight(.semibold)
                }
                .frame(maxWidth: .infinity)
                .padding(.vertical, 14)
                .foregroundStyle(.white)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(viewModel.isGenerating ? Color.indigo.opacity(0.6) : Color.indigo)
                )
            }
            .disabled(viewModel.isGenerating)

            if let errorMessage = viewModel.errorMessage {
                Text(errorMessage)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .multilineTextAlignment(.center)
            }
        }
    }

    @ViewBuilder
    private var resultsSection: some View {
        if !viewModel.prompts.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                Text("GENERATED PROMPTS")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)

                ForEach(viewModel.prompts) { item in
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Sound: \(item.targetSound)")
                                .font(.caption.weight(.bold))
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(Capsule().fill(Color.indigo.opacity(0.14)))
                                .foregroundStyle(.indigo)

                            Spacer()

                            Label("\(item.targetStretchMs) ms hold", systemImage: "timer")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }

                        Text(item.prolongedText)
                            .font(.title3.weight(.semibold))
                            .foregroundStyle(.primary)

                        Text("Aligner text: \(item.cleanText)")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(14)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(
                        RoundedRectangle(cornerRadius: 14, style: .continuous)
                            .fill(Color(.systemBackground))
                    )
                }
            }
        }
    }
}

#Preview {
    ProlongedSpeechView()
}

