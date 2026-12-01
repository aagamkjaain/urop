//
//  modelsessionApp.swift
//  modelsession
//
//  Created by user@89 on 18/11/26.
//

import SwiftUI

@main
struct modelsessionApp: App {
    var body: some Scene {
        WindowGroup {
            TabView {
                Tab("Barista", systemImage: "cup.and.saucer.fill") {
                    ContentView()
                }

                Tab("Prolongation", systemImage: "waveform.and.mic") {
                    ProlongedSpeechView()
                }

                Tab("PictureTalk", systemImage: "photo.on.rectangle.angled") {
                    PictureTalkView()
                }
            }
        }
    }
}
