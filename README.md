# PictureTalk — On-Device Speech-Language Therapy Module

PictureTalk fetches free-license photographs, analyzes them completely on-device using Apple Vision, and generates graded speech/language/stuttering therapy questions using Apple Intelligence (`FoundationModels`) with a deterministic template fallback.

## Project Structure

```
modelsession/
├── modelsessionApp.swift                      # TabView integrating Barista, Prolongation, and PictureTalk
└── PictureTalk/
    ├── Models/
    │   ├── PictureTalkModels.swift            # PhotoTopic, PhotoAsset, SceneFacts, TherapyMode, QuestionLevel, FeatureFlags
    │   └── SessionStore.swift                 # SwiftData models (TherapySessionRecord, QuestionTallyRecord), auto-suggest level, PDF export
    ├── Services/
    │   ├── ImageProvider.swift                # ImageProvider protocol, APIKeyConfig, PhotoSafetyFilter, ImageCacheStore (URLCache + disk + backoff)
    │   ├── PexelsImageProvider.swift          # Pexels JSON search client & Codable models
    │   ├── UnsplashImageProvider.swift        # Unsplash fallback client (download_location ping) + CompositeImageProvider
    │   ├── SceneAnalyzer.swift                # Stage A: Vision requests (classification, animals, humans, body pose, face count, OCR, colors)
    │   └── QuestionGenerator.swift            # Stage B: LanguageModelSession (@Generable streaming), grounding validator, template fallback
    ├── ViewModels/
    │   └── PictureTalkViewModel.swift         # MVVM coordinator, AVSpeechSynthesizer, clinician confirmation, tallies, PDF export
    └── Views/
        └── PictureTalkView.swift              # SwiftUI UI, accessibility, settings sheet, session history sheet
modelsessionTests/
└── PictureTalkTests.swift                     # Unit tests for SceneFacts mapping, template fallback, level validation, grounding & safety
```

## Setup Steps

1. **Device & OS Requirements**:
   - Xcode 26+ / iOS 26.0+ SDK.
   - On-device `FoundationModels` (`LanguageModelSession`) requires an Apple Intelligence-eligible device with Apple Intelligence enabled in **Settings > Apple Intelligence & Siri**. On simulators or unsupported devices, PictureTalk automatically falls back to `TemplateQuestionGenerator`.
2. **API Key Configuration**:
   - Copy `Secrets.xcconfig.example` to `Secrets.xcconfig` and add your free Pexels API key (and optional Unsplash Access Key).
   - Assign `Secrets.xcconfig` in **Project > Info > Configurations**, or enter keys for testing inside the app's **PictureTalk Settings** (gear icon).
   - **Production Note**: Production builds should proxy Pexels/Unsplash requests through your own backend server so API keys never ship in the client binary.
3. **Entitlements & Capabilities**:
   - Outgoing Network Client (for fetching Pexels/Unsplash photos). No cloud inference entitlements are used; all Vision, Foundation Models, SwiftData, and `AVSpeechSynthesizer` processing runs on-device.

## Exact Foundation Models System Instructions & Prompt Templates

Defined in `PictureTalkPrompts` (`PictureTalk/Services/QuestionGenerator.swift`):

- **Scene Understanding System Instructions**:
  > You are a pediatric speech-language pathology assistant. Summarize a photograph strictly from the provided SceneFacts JSON/text. Rules: Mention ONLY objects, animals, colors, poses, and people counts listed in SceneFacts. Never invent unseen people, objects, names, or locations. Keep language plain, warm, and child-friendly. Hedge any action guess (e.g. "looks like they might be...").

- **Question Generation System Instructions**:
  > You are a pediatric speech-language pathologist creating therapy questions for a child looking at a photo. Strict rules: Ground EVERY question ONLY in the confirmed SceneFacts and confirmed objects. Never invent objects, animals, or people not listed. Use short, child-friendly sentences. Adapted Marion Blank levels (original wording): Level 1 (single word, structured): label, point, repeat... Level 2 (phrase/sentence): describe actions, colors/sizes, location, who/what/where. Level 3 (explain/compare/sequence): how things are alike/different, what happened, feelings, what someone could say, tell the steps. Level 4 (predict/reason/problem-solve): what might happen next, why, what could we do if, what if. Generate 5 questions ordered easiest to hardest. Do not repeat the same opening question stem within the 5 questions or from the avoid-stems list.

## Sample Pexels Request & Response Models

- **Request**: `GET https://api.pexels.com/v1/search?query=kite&page=1&per_page=10&orientation=landscape` with header `Authorization: <PEXELS_API_KEY>`
- **Response Models**: `PexelsSearchResponse`, `PexelsPhoto`, `PexelsPhotoSrc` in `PictureTalk/Services/PexelsImageProvider.swift`.

## Known Limitations

- **Action Inference**: Vision body-pose heuristics (`jumping`, `reaching`, `sitting`) and classification labels can misread static poses or occluded limbs; therefore, the **Clinician: Confirm Scene** step is required before generating questions.
- **On-Device Model Availability**: `LanguageModelSession` is unavailable on iOS Simulators and non-Apple-Intelligence devices; the app automatically uses `TemplateQuestionGenerator` in those environments.
- **Grounding Validator**: Uses token-based grounding against `SceneFacts` and known concrete distractors rather than a full semantic parser, so clinician review of generated questions remains good practice.
