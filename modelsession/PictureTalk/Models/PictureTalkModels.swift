//
//  PictureTalkModels.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation

// MARK: - Topics & Photo Models

enum PhotoTopic: String, CaseIterable, Identifiable, Sendable {
    case childPlaying = "child playing"
    case kite = "kite"
    case puddleJump = "puddle jump"
    case baking = "baking"
    case playground = "playground"
    case pets = "pets"
    case park = "park"
    case reading = "reading"

    var id: String { rawValue }

    var displayTitle: String {
        switch self {
        case .childPlaying: return "Playing"
        case .kite: return "Kite"
        case .puddleJump: return "Puddle Jump"
        case .baking: return "Baking"
        case .playground: return "Playground"
        case .pets: return "Pets"
        case .park: return "Park"
        case .reading: return "Reading"
        }
    }
}

struct PhotoAsset: Identifiable, Codable, Equatable, Sendable {
    let id: String
    let imageURL: URL
    let thumbnailURL: URL
    let altText: String
    let tags: [String]
    let photographer: String
    let photographerURL: URL?
    let providerName: String
    let downloadTrackingURL: URL?
}

// MARK: - Stage A: Vision SceneFacts

struct LabeledConfidence: Codable, Equatable, Hashable, Sendable {
    let label: String
    let confidence: Float
}

struct SceneFacts: Codable, Equatable, Sendable {
    var objects: [LabeledConfidence]
    var peopleCount: Int
    var animals: [LabeledConfidence]
    var dominantColors: [String]
    var settingGuess: String?
    var poseHints: [String]
    var recognizedText: [String]
    var altText: String
    var tags: [String]

    /// Flat list of normalized object/animal/tag/setting keywords used for grounding validation.
    var allAllowedTerms: Set<String> {
        var terms = Set<String>()

        for item in objects {
            for word in Self.tokenize(item.label) { terms.insert(word) }
        }
        for animal in animals {
            for word in Self.tokenize(animal.label) { terms.insert(word) }
        }
        for color in dominantColors {
            for word in Self.tokenize(color) { terms.insert(word) }
        }
        if let settingGuess {
            for word in Self.tokenize(settingGuess) { terms.insert(word) }
        }
        for pose in poseHints {
            for word in Self.tokenize(pose) { terms.insert(word) }
        }
        for text in recognizedText {
            for word in Self.tokenize(text) { terms.insert(word) }
        }
        for word in Self.tokenize(altText) { terms.insert(word) }
        for tag in tags {
            for word in Self.tokenize(tag) { terms.insert(word) }
        }
        if peopleCount > 0 {
            terms.formUnion(["person", "people", "child", "children", "kid", "kids", "someone", "they", "he", "she", "face", "hand", "hands"])
        }
        return terms
    }

    nonisolated static func tokenize(_ text: String) -> [String] {
        text.lowercased()
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { $0.count >= 2 }
    }
}

// MARK: - Therapy Modes & Question Levels

enum QuestionLevel: Int, CaseIterable, Identifiable, Codable, Sendable {
    case level1 = 1
    case level2 = 2
    case level3 = 3
    case level4 = 4

    var id: Int { rawValue }

    var shortTitle: String { "L\(rawValue)" }

    var title: String {
        switch self {
        case .level1: return "Level 1 • Label & Point"
        case .level2: return "Level 2 • Describe"
        case .level3: return "Level 3 • Explain & Sequence"
        case .level4: return "Level 4 • Predict & Reason"
        }
    }

    var description: String {
        switch self {
        case .level1: return "Single word, highly structured: find, name, or repeat."
        case .level2: return "Phrase or short sentence: actions, attributes, who/what/where."
        case .level3: return "Explain, compare, feelings, or tell the steps."
        case .level4: return "Predict what happens next, why, or solve a problem."
        }
    }
}

enum TherapyMode: String, CaseIterable, Identifiable, Codable, Sendable {
    case language = "Language"
    case stuttering = "Stuttering"
    case speechSound = "Speech Sound"

    var id: String { rawValue }
}

enum LanguageTarget: String, CaseIterable, Identifiable, Codable, Sendable {
    case general = "General"
    case verbs = "Verbs"
    case adjectives = "Adjectives"
    case prepositions = "Prepositions"
    case sequencing = "Sequencing"
    case inference = "Inference"

    var id: String { rawValue }
}

enum UtteranceLength: String, CaseIterable, Identifiable, Codable, Sendable {
    case word = "Word"
    case phrase = "Phrase"
    case sentence = "Sentence"
    case discourse = "Discourse"

    var id: String { rawValue }
}

enum QuestionOutcome: String, CaseIterable, Identifiable, Codable, Sendable {
    case correct = "Correct"
    case withCue = "With cue"
    case notYet = "Not yet"

    var id: String { rawValue }
}

// MARK: - Feature Flags

struct PictureTalkFeatureFlags {
    private static let aiDisabledKey = "PictureTalk.disableOnDeviceAI"

    static var isOnDeviceAIDisabled: Bool {
        get { UserDefaults.standard.bool(forKey: aiDisabledKey) }
        set { UserDefaults.standard.set(newValue, forKey: aiDisabledKey) }
    }
}
