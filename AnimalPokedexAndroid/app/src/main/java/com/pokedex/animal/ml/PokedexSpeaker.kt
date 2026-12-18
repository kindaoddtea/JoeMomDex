package com.pokedex.animal.ml

import android.content.Context
import android.media.AudioAttributes
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import kotlinx.coroutines.suspendCancellableCoroutine
import java.util.Locale
import kotlin.coroutines.resume

private const val TAG = "PokedexSpeaker"

/**
 * On-device TTS using Android's built-in TextToSpeech engine.
 *
 * This is a fully working implementation that requires no external library.
 * Produces clear speech immediately on all Android devices.
 *
 * When sherpa-onnx (Piper) is available, swap speakBlocking() for the
 * sherpa-onnx OfflineTts call and keep the same interface.
 */
class PokedexSpeaker(
    private val modelDir: String,
) {
    private var tts: TextToSpeech? = null
    private var isReady = false

    /**
     * Must be called before any speakBlocking() calls.
     * Pass application context, not activity context.
     */
    fun init(context: Context) {
        tts = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val result = tts?.setLanguage(Locale.US)
                if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
                    Log.e(TAG, "US English not supported, falling back to device default")
                    tts?.language = Locale.getDefault()
                }
                // Slightly slower, more dramatic delivery
                tts?.setSpeechRate(0.9f)
                tts?.setPitch(0.85f)  // slightly deeper, more Pokédex-like
                tts?.setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                isReady = true
                Log.i(TAG, "TextToSpeech initialized successfully")
                // Pre-warm: fire a silent utterance immediately so the engine is
                // fully initialized before the first real speak() call.
                warmup()
            } else {
                Log.e(TAG, "TextToSpeech initialization failed: status=$status")
            }
        }
    }

    /**
     * Synthesize [text] and block the coroutine until playback completes.
     * Call once per sentence from the streaming narration pipeline.
     */
    suspend fun speakBlocking(text: String) {
        if (!isReady || tts == null) {
            Log.w(TAG, "TTS not ready, skipping: $text")
            return
        }

        val utteranceId = "poke_${System.currentTimeMillis()}"

        // suspendCancellableCoroutine bridges the async TTS callback back into a coroutine
        suspendCancellableCoroutine { cont ->
            tts!!.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(id: String?) {}
                override fun onDone(id: String?) {
                    if (id == utteranceId && cont.isActive) cont.resume(Unit)
                }
                @Deprecated("Deprecated in Java")
                override fun onError(id: String?) {
                    Log.e(TAG, "TTS error for utterance: $id")
                    if (cont.isActive) cont.resume(Unit)
                }
            })

            tts!!.speak(text, TextToSpeech.QUEUE_FLUSH, null, utteranceId)

            cont.invokeOnCancellation {
                tts?.stop()
            }
        }
    }

    /**
     * Fire a silent utterance to force the TTS engine to fully initialize.
     * Call once immediately after init() to eliminate the ~400ms first-utterance latency.
     */
    fun warmup() {
        tts?.speak(" ", TextToSpeech.QUEUE_FLUSH, null, "warmup_${System.currentTimeMillis()}")
    }

    /**
     * Queues all [sentences] in one shot using QUEUE_FLUSH + QUEUE_ADD so the engine
     * plays them back-to-back with no audible gap between sentences.
     *
     * Suspends until the LAST sentence is done (watches for the final utterance ID).
     * This replaces the old pattern of sequential speakBlocking() calls which had a
     * coroutine context-switch gap between sentence 1 and sentence 2.
     */
    suspend fun speakAll(sentences: List<String>) {
        if (!isReady || tts == null || sentences.isEmpty()) return

        val finalId = "poke_final_${System.currentTimeMillis()}"

        suspendCancellableCoroutine { cont ->
            tts!!.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(id: String?) {}
                override fun onDone(id: String?) {
                    if (id == finalId && cont.isActive) cont.resume(Unit)
                }
                @Deprecated("Deprecated in Java")
                override fun onError(id: String?) {
                    Log.e(TAG, "TTS error for utterance: $id")
                    if (cont.isActive) cont.resume(Unit)
                }
            })

            sentences.forEachIndexed { idx, text ->
                val mode = if (idx == 0) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
                val id   = if (idx == sentences.lastIndex) finalId else "poke_s${idx}_${System.currentTimeMillis()}"
                tts!!.speak(text, mode, null, id)
            }

            cont.invokeOnCancellation { tts?.stop() }
        }
    }

    fun stop() {
        tts?.stop()
    }

    fun close() {
        tts?.stop()
        tts?.shutdown()
        tts = null
        isReady = false
    }
}
