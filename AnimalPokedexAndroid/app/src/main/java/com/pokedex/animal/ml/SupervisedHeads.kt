package com.pokedex.animal.ml

import android.content.Context
import kotlin.math.exp
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Lightweight pure-Kotlin MLP heads running directly on BioCLIP 2.5's L2-normalized 1024-d
 * image embedding in < 0.5 ms on mobile CPU.
 *
 * Loaded from assets/ (domestic_gate_v25.json, dog_breed_head_v25.json, cat_breed_head_v25.json).
 */
class SupervisedHeads private constructor(
    val gateHead: MlpHead?,
    val dogHead: MlpHead?,
    val catHead: MlpHead?
) {
    data class GateScores(
        val domesticDogProb: Float,
        val domesticCatProb: Float,
        val wildAnimalProb: Float
    )

    class Layer(
        val outDim: Int,
        val inDim: Int,
        val weights: FloatArray, // row-major [outDim * inDim]
        val bias: FloatArray     // [outDim]
    )

    class MlpHead(
        val inputDim: Int,
        val labels: List<String>,
        val layers: List<Layer>
    ) {
        fun forwardProbs(embedding: FloatArray): FloatArray {
            require(embedding.size == inputDim) {
                "Expected ${inputDim}-d embedding, got ${embedding.size}"
            }
            var x = embedding
            for (li in layers.indices) {
                val layer = layers[li]
                val isLast = (li == layers.lastIndex)
                val out = FloatArray(layer.outDim)
                val w = layer.weights
                val b = layer.bias
                val inD = layer.inDim
                for (row in 0 until layer.outDim) {
                    val base = row * inD
                    var sum = b[row]
                    for (col in 0 until inD) {
                        sum += w[base + col] * x[col]
                    }
                    out[row] = if (isLast) sum else gelu(sum)
                }
                x = out
            }
            return softmaxInPlace(x)
        }

        fun topK(probs: FloatArray, k: Int = 5): List<Pair<String, Float>> {
            val count = minOf(k, probs.size)
            val indices = probs.indices.sortedByDescending { probs[it] }.take(count)
            return indices.map { labels[it] to probs[it] }
        }
    }

    fun isAvailable(): Boolean = gateHead != null && dogHead != null && catHead != null

    fun predictGate(embedding: FloatArray): GateScores? {
        val head = gateHead ?: return null
        if (embedding.size != head.inputDim) return null
        val p = head.forwardProbs(embedding)
        // Class order matches training: [DOMESTIC_DOG, DOMESTIC_CAT, WILD_ANIMAL]
        return GateScores(
            domesticDogProb = p.getOrElse(0) { 0f },
            domesticCatProb = p.getOrElse(1) { 0f },
            wildAnimalProb = p.getOrElse(2) { 1f }
        )
    }

    fun predictDogProbs(embedding: FloatArray): FloatArray? {
        val head = dogHead ?: return null
        if (embedding.size != head.inputDim) return null
        return head.forwardProbs(embedding)
    }

    fun predictCatProbs(embedding: FloatArray): FloatArray? {
        val head = catHead ?: return null
        if (embedding.size != head.inputDim) return null
        return head.forwardProbs(embedding)
    }

    companion object {
        private const val SQRT_2_OVER_PI = 0.7978845608f

        fun loadFromAssets(context: Context): SupervisedHeads {
            val gate = runCatching {
                context.assets.open("domestic_gate_v25.json").bufferedReader().use {
                    parseHeadJson(it.readText())
                }
            }.getOrNull()
            val dog = runCatching {
                context.assets.open("dog_breed_head_v25.json").bufferedReader().use {
                    parseHeadJson(it.readText())
                }
            }.getOrNull()
            val cat = runCatching {
                context.assets.open("cat_breed_head_v25.json").bufferedReader().use {
                    parseHeadJson(it.readText())
                }
            }.getOrNull()
            return SupervisedHeads(gate, dog, cat)
        }

        fun fromJsonStrings(gateJson: String?, dogJson: String?, catJson: String?): SupervisedHeads {
            return SupervisedHeads(
                gateHead = gateJson?.let { parseHeadJson(it) },
                dogHead = dogJson?.let { parseHeadJson(it) },
                catHead = catJson?.let { parseHeadJson(it) }
            )
        }

        private fun gelu(x: Float): Float {
            val x3 = x * x * x
            val inner = SQRT_2_OVER_PI * (x + 0.044715f * x3)
            return 0.5f * x * (1.0f + tanh(inner))
        }

        private fun softmaxInPlace(logits: FloatArray): FloatArray {
            if (logits.isEmpty()) return logits
            var maxVal = Float.NEGATIVE_INFINITY
            for (v in logits) if (v.isFinite() && v > maxVal) maxVal = v
            if (!maxVal.isFinite()) return FloatArray(logits.size)
            var sum = 0f
            for (i in logits.indices) {
                val e = exp((logits[i] - maxVal).toDouble()).toFloat()
                logits[i] = e
                sum += e
            }
            if (sum > 0f) {
                val inv = 1f / sum
                for (i in logits.indices) logits[i] *= inv
            }
            return logits
        }

        /**
         * Allocation-light recursive parser for the fixed head schema:
         * input_dim, labels, layers (weight 2D matrix + bias 1D vector).
         */
        fun parseHeadJson(text: String): MlpHead {
            var pos = 0
            val n = text.length

            fun skipWs() {
                while (pos < n) {
                    val c = text[pos]
                    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') pos++ else break
                }
            }

            fun expect(ch: Char) {
                skipWs()
                require(pos < n && text[pos] == ch) { "Expected '$ch' at $pos" }
                pos++
            }

            fun parseString(): String {
                skipWs()
                require(text[pos] == '"') { "Expected '\"' at $pos" }
                pos++
                val sb = StringBuilder()
                while (pos < n) {
                    val c = text[pos++]
                    if (c == '"') return sb.toString()
                    if (c == '\\') {
                        val esc = text[pos++]
                        when (esc) {
                            '"', '\\', '/' -> sb.append(esc)
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                val hex = text.substring(pos, pos + 4)
                                sb.append(hex.toInt(16).toChar())
                                pos += 4
                            }
                            else -> sb.append(esc)
                        }
                    } else {
                        sb.append(c)
                    }
                }
                error("Unterminated string")
            }

            fun parseFloat(): Float {
                skipWs()
                val start = pos
                while (pos < n) {
                    val c = text[pos]
                    if ((c in '0'..'9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
                        pos++
                    } else break
                }
                return text.substring(start, pos).toFloat()
            }

            fun parseInt(): Int = parseFloat().toInt()

            fun parseStringArray(): List<String> {
                expect('[')
                val out = ArrayList<String>()
                skipWs()
                if (text[pos] == ']') {
                    pos++
                    return out
                }
                while (true) {
                    out.add(parseString())
                    skipWs()
                    if (text[pos] == ',') {
                        pos++
                    } else {
                        expect(']')
                        return out
                    }
                }
            }

            fun parseFloatArray(): FloatArray {
                expect('[')
                val list = ArrayList<Float>(1024)
                skipWs()
                if (text[pos] == ']') {
                    pos++
                    return FloatArray(0)
                }
                while (true) {
                    list.add(parseFloat())
                    skipWs()
                    if (text[pos] == ',') {
                        pos++
                    } else {
                        expect(']')
                        val arr = FloatArray(list.size)
                        for (i in list.indices) arr[i] = list[i]
                        return arr
                    }
                }
            }

            fun parseMatrix(expectedInDim: Int): Pair<Int, FloatArray> {
                expect('[')
                val rows = ArrayList<FloatArray>(512)
                skipWs()
                if (text[pos] == ']') {
                    pos++
                    return 0 to FloatArray(0)
                }
                while (true) {
                    rows.add(parseFloatArray())
                    skipWs()
                    if (text[pos] == ',') {
                        pos++
                    } else {
                        expect(']')
                        val outDim = rows.size
                        val inDim = if (outDim > 0) rows[0].size else expectedInDim
                        val flat = FloatArray(outDim * inDim)
                        for (r in 0 until outDim) {
                            System.arraycopy(rows[r], 0, flat, r * inDim, inDim)
                        }
                        return outDim to flat
                    }
                }
            }

            fun parseLayer(prevDim: Int): Layer {
                expect('{')
                var outDim = 0
                var inDim = prevDim
                var w = FloatArray(0)
                var b = FloatArray(0)
                while (true) {
                    val key = parseString()
                    expect(':')
                    when (key) {
                        "weight" -> {
                            val (rows, flat) = parseMatrix(prevDim)
                            outDim = rows
                            if (rows > 0) inDim = flat.size / rows
                            w = flat
                        }
                        "bias" -> b = parseFloatArray()
                        else -> error("Unexpected layer key: $key")
                    }
                    skipWs()
                    if (text[pos] == ',') {
                        pos++
                    } else {
                        expect('}')
                        return Layer(outDim = outDim, inDim = inDim, weights = w, bias = b)
                    }
                }
            }

            var inputDim = 1024
            var labels: List<String> = emptyList()
            val layers = ArrayList<Layer>()
            expect('{')
            while (true) {
                val key = parseString()
                expect(':')
                when (key) {
                    "input_dim" -> inputDim = parseInt()
                    "labels" -> labels = parseStringArray()
                    "layers" -> {
                        expect('[')
                        skipWs()
                        var prevDim = inputDim
                        if (text[pos] != ']') {
                            while (true) {
                                val layer = parseLayer(prevDim)
                                prevDim = layer.outDim
                                layers.add(layer)
                                skipWs()
                                if (text[pos] == ',') pos++ else {
                                    expect(']')
                                    break
                                }
                            }
                        } else {
                            pos++
                        }
                    }
                    else -> error("Unexpected root key: $key")
                }
                skipWs()
                if (text[pos] == ',') {
                    pos++
                } else {
                    expect('}')
                    break
                }
            }
            return MlpHead(inputDim = inputDim, labels = labels, layers = layers)
        }
    }
}
