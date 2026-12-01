//
//  QuestionGenerator.swift
//  modelsession
//
//  Created by user@89 on 19/11/26.
//

import Foundation
import FoundationModels

// MARK: - Stage B: @Generable Models

@Generable
struct SceneUnderstanding: Equatable, Sendable {
    @Guide(description: "One plain, child-friendly sentence describing only what is visibly in SceneFacts.")
    var summary: String

    @Guide(description: "Best-guess action hedged with words like 'might be' or 'appears to be', based only on SceneFacts.")
    var likelyAction: String

    @Guide(description: "Key visible objects or animals grounded strictly in SceneFacts.")
    var keyObjects: [String]

    @Guide(description: "Optional gentle mood or feeling if people/animals are present, otherwise nil.")
    var emotionOrMood: String?

    @Guide(description: "Optional simple cause-and-effect idea grounded in the scene, otherwise nil.")
    var plausibleCauseAndEffect: String?
}

@Generable
struct GradedQuestion: Equatable, Sendable {
    @Guide(description: "Marion Blank adapted level from 1 to 4.")
    var level: Int

    @Guide(description: "Short, child-friendly question grounded strictly in the confirmed scene facts.")
    var text: String

    @Guide(description: "Short clinician-only expected answer hint.")
    var expectedAnswerHint: String

    @Guide(description: "Target focus such as verbs, adjectives, prepositions, sequencing, inference, labeling, or speech sound.")
    var targetFocus: String
}

@Generable
struct GradedQuestionBatch: Equatable, Sendable {
    @Guide(description: "Exactly 5 graded questions ordered easiest to hardest, with distinct opening stems.")
    var questions: [GradedQuestion]
}

@Generable
struct SpeechSoundSuggestions: Equatable, Sendable {
    @Guide(description: "3 to 5 photo-related words containing the requested target speech sound.")
    var targetWords: [String]
}

// MARK: - Prompt Templates (Exact System Instructions & Prompts)

enum PictureTalkPrompts {
    static let sceneSystemInstructions = """
    You are a pediatric speech-language pathology assistant.
    Summarize a photograph strictly from the provided SceneFacts JSON/text.
    Rules:
    - Mention ONLY objects, animals, colors, poses, and people counts listed in SceneFacts.
    - Never invent unseen people, objects, names, or locations.
    - Keep language plain, warm, and child-friendly.
    - Hedge any action guess (e.g. "looks like they might be...").
    """

    static func sceneUnderstandingPrompt(facts: SceneFacts) -> String {
        """
        SceneFacts:
        - Objects: \(facts.objects.map { "\($0.label) (\(Int($0.confidence * 100))%)" }.joined(separator: ", "))
        - Animals: \(facts.animals.map { "\($0.label) (\(Int($0.confidence * 100))%)" }.joined(separator: ", "))
        - People count: \(facts.peopleCount)
        - Pose hints: \(facts.poseHints.joined(separator: ", "))
        - Dominant colors: \(facts.dominantColors.joined(separator: ", "))
        - Setting guess: \(facts.settingGuess ?? "unknown")
        - Recognized text: \(facts.recognizedText.joined(separator: ", "))
        - Photo alt text: \(facts.altText)

        Produce a SceneUnderstanding strictly grounded in these facts.
        """
    }

    static let questionSystemInstructions = """
    You are a pediatric speech-language pathologist creating therapy questions for a child looking at a photo.
    Strict rules:
    - Ground EVERY question ONLY in the confirmed SceneFacts and confirmed objects. Never invent objects, animals, or people not listed.
    - Use short, child-friendly sentences.
    - Adapted Marion Blank levels (original wording):
      Level 1 (single word, structured): label, point, repeat (e.g. "Can you point to the ___?", "What is this called?").
      Level 2 (phrase/sentence): describe actions, colors/sizes, location, who/what/where.
      Level 3 (explain/compare/sequence): how things are alike/different, what happened, feelings, what someone could say, tell the steps.
      Level 4 (predict/reason/problem-solve): what might happen next, why, what could we do if, what if.
    - Generate 5 questions ordered easiest to hardest.
    - Do not repeat the same opening question stem within the 5 questions or from the avoid-stems list.
    """

    static func questionGenerationPrompt(
        scene: SceneUnderstanding,
        facts: SceneFacts,
        level: QuestionLevel,
        mode: TherapyMode,
        languageTarget: LanguageTarget,
        utteranceLength: UtteranceLength,
        targetSound: String,
        avoidStems: [String]
    ) -> String {
        var modeDetail = ""
        switch mode {
        case .language:
            modeDetail = "Therapy Mode: Language. Target focus: \(languageTarget.rawValue)."
        case .stuttering:
            modeDetail = "Therapy Mode: Stuttering. Use calm, supportive, zero-pressure phrasing. Target utterance length: \(utteranceLength.rawValue). Avoid rushing or demand words like 'quickly'."
        case .speechSound:
            let sound = targetSound.trimmingCharacters(in: .whitespacesAndNewlines)
            modeDetail = "Therapy Mode: Speech Sound. Elicit photo-related words containing the target sound '\(sound.isEmpty ? "s" : sound)'."
        }

        let stemsText = avoidStems.isEmpty ? "None" : avoidStems.joined(separator: " | ")

        return """
        Confirmed Scene Summary: \(scene.summary)
        Likely Action: \(scene.likelyAction)
        Confirmed Objects: \(scene.keyObjects.joined(separator: ", "))
        People count: \(facts.peopleCount)
        Animals: \(facts.animals.map(\.label).joined(separator: ", "))
        Colors: \(facts.dominantColors.joined(separator: ", "))
        Setting: \(facts.settingGuess ?? "general")

        Requested Level: \(level.rawValue) (\(level.title))
        \(modeDetail)
        Avoid repeating these opening stems: \(stemsText)

        Generate 5 graded questions for Level \(level.rawValue), ordered easiest to hardest.
        """
    }
}

// MARK: - Grounding & Level Validation

enum QuestionGroundingValidator {
    private static let allowedGenericWords: Set<String> = [
        // Question & grammar words
        "what", "who", "where", "when", "why", "how", "which", "can", "you", "find", "point", "show",
        "tell", "say", "look", "see", "this", "that", "these", "those", "the", "and", "with", "for",
        "from", "into", "onto", "near", "next", "about", "like", "same", "different", "feel", "feeling",
        "happen", "happens", "happened", "will", "might", "could", "would", "should", "doing", "going",
        "called", "name", "word", "color", "colors", "size", "big", "small", "little", "first", "then",
        "after", "before", "steps", "story", "picture", "photo", "here", "there", "one", "two", "some",
        "many", "more", "else", "maybe", "think", "guess", "sound", "easy", "slow", "smooth", "practice",
        "are", "is", "was", "were", "have", "has", "had", "does", "did", "make", "made", "take", "took",
        "your", "our", "their", "her", "his", "she", "they", "them", "its", "it", "not", "yes", "if",
        "or", "in", "on", "at", "to", "of", "by", "up", "down", "out", "off", "over", "under", "together",
        "because", "problem", "solve", "start", "finish", "today", "way", "part", "things", "thing"
    ]

    /// Checks that a question's concrete nouns/topics are grounded in `SceneFacts` (plus confirmed objects)
    /// and do not invent unrelated objects/animals.
    static func isGrounded(_ questionText: String, in facts: SceneFacts, confirmedObjects: [String] = []) -> Bool {
        var allowed = facts.allAllowedTerms
        for obj in confirmedObjects {
            for token in SceneFacts.tokenize(obj) {
                allowed.insert(token)
            }
        }

        let tokens = SceneFacts.tokenize(questionText)
        guard !tokens.isEmpty else { return false }

        // Require at least one scene-grounded term OR a generic photo reference when scene is sparse,
        // and reject known concrete distractors (common animals/objects) if absent from SceneFacts.
        let knownConcreteDistractors: Set<String> = [
            "elephant", "giraffe", "lion", "tiger", "train", "airplane", "helicopter", "hospital",
            "doctor", "ambulance", "fire", "sword", "gun", "monster", "alien", "rocket", "robot",
            "pizza", "hamburger", "bicycle", "motorcycle", "boat", "ship", "horse", "cow", "pig"
        ]

        for token in tokens {
            if knownConcreteDistractors.contains(token) && !allowed.contains(token) {
                return false
            }
        }

        if allowed.isEmpty { return true }
        let hasSceneAnchor = tokens.contains { allowed.contains($0) }
        return hasSceneAnchor || tokens.allSatisfy { allowedGenericWords.contains($0) || allowed.contains($0) }
    }

    static func stem(of questionText: String) -> String {
        let words = SceneFacts.tokenize(questionText)
        return words.prefix(3).joined(separator: " ")
    }
}

// MARK: - Non-AI Template Fallback

enum TemplateQuestionGenerator {
    static func sceneUnderstanding(from facts: SceneFacts) -> SceneUnderstanding {
        var parts: [String] = []
        if facts.peopleCount > 0 {
            parts.append(facts.peopleCount == 1 ? "There is a person" : "There are \(facts.peopleCount) people")
        }
        if let firstAnimal = facts.animals.first?.label {
            parts.append(parts.isEmpty ? "There is a \(firstAnimal)" : "with a \(firstAnimal)")
        }
        let topObjects = facts.objects.prefix(3).map(\.label)
        if !topObjects.isEmpty {
            let objList = topObjects.joined(separator: ", ")
            parts.append(parts.isEmpty ? "This photo shows \(objList)" : "near \(objList)")
        }
        if let setting = facts.settingGuess {
            parts.append("in a \(setting) setting")
        }

        let summary: String
        if parts.isEmpty {
            summary = facts.altText.isEmpty ? "This photo shows an everyday scene." : facts.altText
        } else {
            summary = parts.joined(separator: " ") + "."
        }

        let action: String
        if let pose = facts.poseHints.first {
            action = "Someone appears to be \(pose)."
        } else if !facts.altText.isEmpty {
            action = "It looks like \(facts.altText.lowercased())."
        } else {
            action = "They appear to be spending time together."
        }

        let keyObjects = Array(Set(
            facts.objects.prefix(5).map(\.label) +
            facts.animals.prefix(3).map(\.label)
        )).sorted()

        return SceneUnderstanding(
            summary: summary,
            likelyAction: action,
            keyObjects: keyObjects.isEmpty ? ["scene"] : keyObjects,
            emotionOrMood: facts.peopleCount > 0 ? "calm and engaged" : nil,
            plausibleCauseAndEffect: nil
        )
    }

    static func generateQuestions(
        scene: SceneUnderstanding,
        facts: SceneFacts,
        level: QuestionLevel,
        mode: TherapyMode,
        languageTarget: LanguageTarget,
        utteranceLength: UtteranceLength,
        targetSound: String
    ) -> [GradedQuestion] {
        let primaryObject = scene.keyObjects.first ?? facts.animals.first?.label ?? "this"
        let secondaryObject = scene.keyObjects.dropFirst().first ?? facts.dominantColors.first ?? "picture"
        let color = facts.dominantColors.first ?? "bright"
        let pose = facts.poseHints.first ?? "here"
        let subject = facts.peopleCount > 0 ? "the person" : "the \(primaryObject)"

        let focusLabel = mode == .speechSound
            ? "speech sound (\(targetSound.isEmpty ? "target" : targetSound))"
            : (mode == .stuttering ? "\(utteranceLength.rawValue.lowercased()) fluency" : languageTarget.rawValue.lowercased())

        switch level {
        case .level1:
            return [
                GradedQuestion(level: 1, text: "Can you point to the \(primaryObject)?", expectedAnswerHint: "Child points to \(primaryObject).", targetFocus: "labeling"),
                GradedQuestion(level: 1, text: "What is this called: \(primaryObject)?", expectedAnswerHint: "Single word: \(primaryObject).", targetFocus: focusLabel),
                GradedQuestion(level: 1, text: "Show me something \(color) in the photo.", expectedAnswerHint: "Points to a \(color) area.", targetFocus: "adjectives"),
                GradedQuestion(level: 1, text: "Can you find the \(secondaryObject)?", expectedAnswerHint: "Points to or names \(secondaryObject).", targetFocus: "labeling"),
                GradedQuestion(level: 1, text: "Say '\(primaryObject)' nice and easy.", expectedAnswerHint: "Single word repetition: \(primaryObject).", targetFocus: focusLabel)
            ]
        case .level2:
            return [
                GradedQuestion(level: 2, text: "What is \(subject) doing right now?", expectedAnswerHint: "Short phrase about \(pose) or \(scene.likelyAction).", targetFocus: "verbs"),
                GradedQuestion(level: 2, text: "Where is the \(primaryObject) in this picture?", expectedAnswerHint: "Location phrase (e.g. near, in front, outside).", targetFocus: "prepositions"),
                GradedQuestion(level: 2, text: "What color is the \(primaryObject)?", expectedAnswerHint: "Color word such as \(color).", targetFocus: "adjectives"),
                GradedQuestion(level: 2, text: "Who or what do you see next to the \(primaryObject)?", expectedAnswerHint: "Names \(secondaryObject) or person.", targetFocus: focusLabel),
                GradedQuestion(level: 2, text: "Tell me one short sentence about the \(primaryObject).", expectedAnswerHint: "Short phrase/sentence describing the \(primaryObject).", targetFocus: focusLabel)
            ]
        case .level3:
            return [
                GradedQuestion(level: 3, text: "How are the \(primaryObject) and \(secondaryObject) alike or different?", expectedAnswerHint: "Compares size, color, or use.", targetFocus: "comparing"),
                GradedQuestion(level: 3, text: "How do you think \(subject) might be feeling?", expectedAnswerHint: "Emotion word like happy, focused, or calm.", targetFocus: "inference"),
                GradedQuestion(level: 3, text: "What could \(subject) say right now?", expectedAnswerHint: "Simple dialogue fitting the scene.", targetFocus: focusLabel),
                GradedQuestion(level: 3, text: "What happened right before this photo was taken?", expectedAnswerHint: "Logical preceding step.", targetFocus: "sequencing"),
                GradedQuestion(level: 3, text: "Can you tell the steps of what is happening here?", expectedAnswerHint: "First / next / then sequence.", targetFocus: "sequencing")
            ]
        case .level4:
            return [
                GradedQuestion(level: 4, text: "What do you think will happen next with the \(primaryObject)?", expectedAnswerHint: "Reasonable prediction grounded in the scene.", targetFocus: "inference"),
                GradedQuestion(level: 4, text: "Why is \(subject) \(pose) here?", expectedAnswerHint: "Cause/reason explaining the action.", targetFocus: "inference"),
                GradedQuestion(level: 4, text: "What if the \(primaryObject) moved or fell? What could we do?", expectedAnswerHint: "Simple problem-solving step.", targetFocus: "problem-solving"),
                GradedQuestion(level: 4, text: "How would this scene change if it started raining?", expectedAnswerHint: "Predicts an adjustment (go inside, umbrella).", targetFocus: focusLabel),
                GradedQuestion(level: 4, text: "What would you do if you were in this picture?", expectedAnswerHint: "Personal reasoning connected to the scene.", targetFocus: "inference")
            ]
        }
    }
}

// MARK: - QuestionGenerator Service

@MainActor
final class QuestionGenerator {
    enum AvailabilityStatus: Equatable {
        case available
        case disabledByFlag
        case deviceNotEligible
        case appleIntelligenceNotEnabled
        case modelNotReady

        var bannerMessage: String? {
            switch self {
            case .available: return nil
            case .disabledByFlag: return "On-device AI is disabled in Settings — using template fallback."
            case .deviceNotEligible: return "Device doesn't support Apple Intelligence — using template fallback."
            case .appleIntelligenceNotEnabled: return "Apple Intelligence is off in Settings — using template fallback."
            case .modelNotReady: return "Apple Intelligence model is still preparing — using template fallback."
            }
        }
    }

    var availabilityStatus: AvailabilityStatus {
        if PictureTalkFeatureFlags.isOnDeviceAIDisabled {
            return .disabledByFlag
        }
        switch SystemLanguageModel.default.availability {
        case .available:
            return .available
        case .unavailable(.deviceNotEligible):
            return .deviceNotEligible
        case .unavailable(.appleIntelligenceNotEnabled):
            return .appleIntelligenceNotEnabled
        case .unavailable(.modelNotReady):
            return .modelNotReady
        case .unavailable:
            return .deviceNotEligible
        }
    }

    /// Stage B-1: Streams a `SceneUnderstanding` from `SceneFacts`, or falls back to templates if unavailable.
    func analyzeScene(
        facts: SceneFacts,
        onPartial: @escaping (SceneUnderstanding) -> Void
    ) async -> (scene: SceneUnderstanding, usedFallback: Bool) {
        guard availabilityStatus == .available else {
            let fallback = TemplateQuestionGenerator.sceneUnderstanding(from: facts)
            onPartial(fallback)
            return (fallback, true)
        }

        let prompt = PictureTalkPrompts.sceneUnderstandingPrompt(facts: facts)

        for attempt in 0..<2 {
            do {
                let session = LanguageModelSession(instructions: PictureTalkPrompts.sceneSystemInstructions)
                if attempt == 0 {
                    let stream = session.streamResponse(to: prompt, generating: SceneUnderstanding.self)
                    var latest: SceneUnderstanding?
                    for try await partial in stream {
                        if let summary = partial.content.summary,
                           let likelyAction = partial.content.likelyAction {
                            let partialScene = SceneUnderstanding(
                                summary: summary,
                                likelyAction: likelyAction,
                                keyObjects: partial.content.keyObjects ?? [],
                                emotionOrMood: partial.content.emotionOrMood,
                                plausibleCauseAndEffect: partial.content.plausibleCauseAndEffect
                            )
                            latest = partialScene
                            onPartial(partialScene)
                        }
                    }
                    if let latest, !latest.summary.isEmpty {
                        return (latest, false)
                    }
                } else {
                    let response = try await session.respond(to: prompt, generating: SceneUnderstanding.self)
                    onPartial(response.content)
                    return (response.content, false)
                }
            } catch let genError as LanguageModelSession.GenerationError {
                if case .exceededContextWindowSize = genError { continue }
                if case .guardrailViolation = genError { continue }
                break
            } catch {
                break
            }
        }

        let fallback = TemplateQuestionGenerator.sceneUnderstanding(from: facts)
        onPartial(fallback)
        return (fallback, true)
    }

    /// Stage B-2: Streams 5 graded questions for the clinician-confirmed scene, validates grounding, and avoids repeated stems.
    func generateQuestions(
        scene: SceneUnderstanding,
        facts: SceneFacts,
        level: QuestionLevel,
        mode: TherapyMode,
        languageTarget: LanguageTarget,
        utteranceLength: UtteranceLength,
        targetSound: String,
        previousStems: [String],
        onPartial: @escaping ([GradedQuestion]) -> Void
    ) async -> (questions: [GradedQuestion], usedFallback: Bool) {
        guard availabilityStatus == .available else {
            let fallback = TemplateQuestionGenerator.generateQuestions(
                scene: scene,
                facts: facts,
                level: level,
                mode: mode,
                languageTarget: languageTarget,
                utteranceLength: utteranceLength,
                targetSound: targetSound
            )
            onPartial(fallback)
            return (fallback, true)
        }

        let prompt = PictureTalkPrompts.questionGenerationPrompt(
            scene: scene,
            facts: facts,
            level: level,
            mode: mode,
            languageTarget: languageTarget,
            utteranceLength: utteranceLength,
            targetSound: targetSound,
            avoidStems: previousStems
        )

        for attempt in 0..<2 {
            do {
                let session = LanguageModelSession(instructions: PictureTalkPrompts.questionSystemInstructions)
                if attempt == 0 {
                    let stream = session.streamResponse(to: prompt, generating: GradedQuestionBatch.self)
                    var finalBatch: [GradedQuestion] = []
                    for try await partial in stream {
                        let partialQuestions: [GradedQuestion] = (partial.content.questions ?? []).compactMap { item in
                            guard let text = item.text, !text.isEmpty else { return nil }
                            return GradedQuestion(
                                level: item.level ?? level.rawValue,
                                text: text,
                                expectedAnswerHint: item.expectedAnswerHint ?? "",
                                targetFocus: item.targetFocus ?? languageTarget.rawValue
                            )
                        }
                        if !partialQuestions.isEmpty {
                            finalBatch = partialQuestions
                            onPartial(partialQuestions)
                        }
                    }

                    let validated = validateAndFill(
                        candidates: finalBatch,
                        scene: scene,
                        facts: facts,
                        level: level,
                        mode: mode,
                        languageTarget: languageTarget,
                        utteranceLength: utteranceLength,
                        targetSound: targetSound,
                        previousStems: previousStems
                    )
                    if !validated.isEmpty {
                        onPartial(validated)
                        return (validated, false)
                    }
                } else {
                    let response = try await session.respond(to: prompt, generating: GradedQuestionBatch.self)
                    let validated = validateAndFill(
                        candidates: response.content.questions,
                        scene: scene,
                        facts: facts,
                        level: level,
                        mode: mode,
                        languageTarget: languageTarget,
                        utteranceLength: utteranceLength,
                        targetSound: targetSound,
                        previousStems: previousStems
                    )
                    if !validated.isEmpty {
                        onPartial(validated)
                        return (validated, false)
                    }
                }
            } catch let genError as LanguageModelSession.GenerationError {
                if case .exceededContextWindowSize = genError { continue }
                if case .guardrailViolation = genError { continue }
                break
            } catch {
                break
            }
        }

        let fallback = TemplateQuestionGenerator.generateQuestions(
            scene: scene,
            facts: facts,
            level: level,
            mode: mode,
            languageTarget: languageTarget,
            utteranceLength: utteranceLength,
            targetSound: targetSound
        )
        onPartial(fallback)
        return (fallback, true)
    }

    func suggestSpeechSoundWords(
        targetSound: String,
        scene: SceneUnderstanding,
        facts: SceneFacts
    ) async -> [String] {
        let sound = targetSound.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !sound.isEmpty else { return [] }

        if availabilityStatus == .available {
            do {
                let session = LanguageModelSession(instructions: "Suggest 3 to 5 simple, child-friendly words from the scene that contain the target speech sound.")
                let prompt = "Scene objects: \(scene.keyObjects.joined(separator: ", ")). Summary: \(scene.summary). Target sound: '\(sound)'."
                let response = try await session.respond(to: prompt, generating: SpeechSoundSuggestions.self)
                if !response.content.targetWords.isEmpty {
                    return response.content.targetWords
                }
            } catch {
                // Fall back to deterministic scene word filtering below
            }
        }

        let pool = Set(scene.keyObjects + facts.objects.map(\.label) + facts.animals.map(\.label) + facts.dominantColors)
        return pool.filter { $0.lowercased().contains(sound) }.sorted()
    }

    private func validateAndFill(
        candidates: [GradedQuestion],
        scene: SceneUnderstanding,
        facts: SceneFacts,
        level: QuestionLevel,
        mode: TherapyMode,
        languageTarget: LanguageTarget,
        utteranceLength: UtteranceLength,
        targetSound: String,
        previousStems: [String]
    ) -> [GradedQuestion] {
        var seenStems = Set(previousStems)
        var accepted: [GradedQuestion] = []

        for q in candidates {
            guard QuestionGroundingValidator.isGrounded(q.text, in: facts, confirmedObjects: scene.keyObjects) else {
                continue
            }
            let stem = QuestionGroundingValidator.stem(of: q.text)
            guard !stem.isEmpty, !seenStems.contains(stem) else {
                continue
            }
            seenStems.insert(stem)
            accepted.append(
                GradedQuestion(
                    level: min(4, max(1, q.level)),
                    text: q.text,
                    expectedAnswerHint: q.expectedAnswerHint,
                    targetFocus: q.targetFocus
                )
            )
            if accepted.count == 5 { break }
        }

        if accepted.count < 5 {
            let fallback = TemplateQuestionGenerator.generateQuestions(
                scene: scene,
                facts: facts,
                level: level,
                mode: mode,
                languageTarget: languageTarget,
                utteranceLength: utteranceLength,
                targetSound: targetSound
            )
            for item in fallback where accepted.count < 5 {
                let stem = QuestionGroundingValidator.stem(of: item.text)
                if !seenStems.contains(stem) {
                    seenStems.insert(stem)
                    accepted.append(item)
                }
            }
        }

        return accepted.sorted { $0.level < $1.level }
    }
}
