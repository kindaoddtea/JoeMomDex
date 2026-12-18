#include <jni.h>
#include <arm_neon.h>
#include <android/log.h>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <thread>
#include <future>
#include <cstdint>
#include <cstring>

// Fast ARM NEON dot product between dim-aligned (multiple of 16) FP32 vectors
static inline float dotProductNeonFp32(const float* __restrict a, const float* __restrict b, int dim) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);

    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i),      vld1q_f32(b + i));
        sum1 = vfmaq_f32(sum1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        sum2 = vfmaq_f32(sum2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        sum3 = vfmaq_f32(sum3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    for (; i + 4 <= dim; i += 4) {
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i), vld1q_f32(b + i));
    }

    float32x4_t sum01 = vaddq_f32(sum0, sum1);
    float32x4_t sum23 = vaddq_f32(sum2, sum3);
    float total = vaddvq_f32(vaddq_f32(sum01, sum23));
    for (; i < dim; ++i) total += a[i] * b[i];
    return total;
}

// Fast ARM NEON dot product of FP32 query against dim-aligned FP16 embeddings (supports 768, 1024, etc.)
static inline float dotProductNeonFp16(const float* __restrict a, const uint16_t* __restrict b, int dim) {
    float32x4_t sum0 = vdupq_n_f32(0.0f);
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);

    int i = 0;
    for (; i + 16 <= dim; i += 16) {
        uint16x8_t h0 = vld1q_u16(b + i);
        uint16x8_t h1 = vld1q_u16(b + i + 8);
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i),      vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h0))));
        sum1 = vfmaq_f32(sum1, vld1q_f32(a + i + 4),  vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h0))));
        sum2 = vfmaq_f32(sum2, vld1q_f32(a + i + 8),  vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h1))));
        sum3 = vfmaq_f32(sum3, vld1q_f32(a + i + 12), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h1))));
    }
    for (; i + 8 <= dim; i += 8) {
        uint16x8_t h = vld1q_u16(b + i);
        sum0 = vfmaq_f32(sum0, vld1q_f32(a + i),     vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h))));
        sum1 = vfmaq_f32(sum1, vld1q_f32(a + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h))));
    }

    float32x4_t sum01 = vaddq_f32(sum0, sum1);
    float32x4_t sum23 = vaddq_f32(sum2, sum3);
    float total = vaddvq_f32(vaddq_f32(sum01, sum23));
    for (; i < dim; ++i) {
        __fp16 hv;
        std::memcpy(&hv, b + i, sizeof(uint16_t));
        total += a[i] * static_cast<float>(hv);
    }
    return total;
}

struct Match {
    int index;
    float similarity;
    float probability;
};

static jfloatArray computeTopKAndSoftmax(
    JNIEnv* env,
    const std::vector<float>& similarities,
    int numSpecies,
    int topK,
    float logitScale
) {
    using Pair = std::pair<float, int>;
    std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> minHeap;

    float maxSim = -1e9f;
    for (int i = 0; i < numSpecies; ++i) {
        float s = similarities[i];
        if (s > maxSim) maxSim = s;

        if (static_cast<int>(minHeap.size()) < topK) {
            minHeap.push({s, i});
        } else if (s > minHeap.top().first) {
            minHeap.pop();
            minHeap.push({s, i});
        }
    }

    double sumExp = 0.0;
    for (int i = 0; i < numSpecies; ++i) {
        sumExp += std::exp(static_cast<double>(logitScale * (similarities[i] - maxSim)));
    }

    std::vector<Match> topMatches;
    while (!minHeap.empty()) {
        auto [sim, idx] = minHeap.top();
        minHeap.pop();
        double p = std::exp(static_cast<double>(logitScale * (sim - maxSim))) / sumExp;
        topMatches.push_back({idx, sim, static_cast<float>(p)});
    }
    std::reverse(topMatches.begin(), topMatches.end());

    int resultCount = static_cast<int>(topMatches.size());
    jfloatArray result = env->NewFloatArray(resultCount * 3);
    std::vector<float> flat(resultCount * 3);
    for (int i = 0; i < resultCount; ++i) {
        flat[i * 3 + 0] = static_cast<float>(topMatches[i].index);
        flat[i * 3 + 1] = topMatches[i].similarity;
        flat[i * 3 + 2] = topMatches[i].probability;
    }
    env->SetFloatArrayRegion(result, 0, resultCount * 3, flat.data());
    return result;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_pokedex_animal_ml_SimilarityEngine_nativeSearchTopK(
    JNIEnv* env,
    jobject /* thiz */,
    jfloatArray queryArray,
    jobject dbBuffer,       // Direct FloatBuffer (numSpecies * 768 floats)
    jint numSpecies,
    jint embedDim,
    jint topK,
    jfloat logitScale
) {
    if (!queryArray || !dbBuffer || embedDim <= 0 || numSpecies <= 0) {
        return nullptr;
    }

    const float* db = static_cast<const float*>(env->GetDirectBufferAddress(dbBuffer));
    if (!db) return nullptr;

    jfloat* queryElements = env->GetFloatArrayElements(queryArray, nullptr);
    if (!queryElements) return nullptr;
    const float* query = queryElements;

    const int numThreads = std::max(1u, std::min(6u, std::thread::hardware_concurrency()));
    const int chunkSize = (numSpecies + numThreads - 1) / numThreads;
    std::vector<float> similarities(numSpecies);

    std::vector<std::future<void>> futures;
    const int dim = static_cast<int>(embedDim);
    for (int t = 0; t < numThreads; ++t) {
        int start = t * chunkSize;
        int end = std::min(start + chunkSize, static_cast<int>(numSpecies));
        if (start >= end) break;

        futures.push_back(std::async(std::launch::async, [start, end, dim, query, db, &similarities]() {
            for (int i = start; i < end; ++i) {
                const float* candidate = db + (static_cast<size_t>(i) * dim);
                similarities[i] = dotProductNeonFp32(query, candidate, dim);
            }
        }));
    }

    for (auto& f : futures) {
        f.get();
    }

    jfloatArray result = computeTopKAndSoftmax(env, similarities, numSpecies, topK, logitScale);
    env->ReleaseFloatArrayElements(queryArray, queryElements, JNI_ABORT);
    return result;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_pokedex_animal_ml_SimilarityEngine_nativeSearchTopKFp16(
    JNIEnv* env,
    jobject /* thiz */,
    jfloatArray queryArray,
    jobject dbBuffer,       // Direct ByteBuffer over FP16 rows (numSpecies * 768 halves)
    jint numSpecies,
    jint embedDim,
    jint topK,
    jfloat logitScale
) {
    if (!queryArray || !dbBuffer || embedDim <= 0 || numSpecies <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, "SimilarityEngine",
            "nativeSearchTopKFp16: invalid args (queryArray=%p, dbBuffer=%p, dim=%d, num=%d)",
            queryArray, dbBuffer, embedDim, numSpecies);
        return nullptr;
    }

    const uint16_t* db = static_cast<const uint16_t*>(env->GetDirectBufferAddress(dbBuffer));
    if (!db) {
        __android_log_print(ANDROID_LOG_ERROR, "SimilarityEngine",
            "nativeSearchTopKFp16: GetDirectBufferAddress returned nullptr for dbBuffer!");
        return nullptr;
    }

    jfloat* queryElements = env->GetFloatArrayElements(queryArray, nullptr);
    if (!queryElements) {
        __android_log_print(ANDROID_LOG_ERROR, "SimilarityEngine",
            "nativeSearchTopKFp16: GetFloatArrayElements returned nullptr for queryArray!");
        return nullptr;
    }
    const float* query = queryElements;

    const int numThreads = std::max(1u, std::min(6u, std::thread::hardware_concurrency()));
    const int chunkSize = (numSpecies + numThreads - 1) / numThreads;
    std::vector<float> similarities(numSpecies);

    std::vector<std::future<void>> futures;
    const int dim = static_cast<int>(embedDim);
    for (int t = 0; t < numThreads; ++t) {
        int start = t * chunkSize;
        int end = std::min(start + chunkSize, static_cast<int>(numSpecies));
        if (start >= end) break;

        futures.push_back(std::async(std::launch::async, [start, end, dim, query, db, &similarities]() {
            for (int i = start; i < end; ++i) {
                const uint16_t* candidate = db + (static_cast<size_t>(i) * dim);
                similarities[i] = dotProductNeonFp16(query, candidate, dim);
            }
        }));
    }

    for (auto& f : futures) {
        f.get();
    }

    jfloatArray result = computeTopKAndSoftmax(env, similarities, numSpecies, topK, logitScale);
    env->ReleaseFloatArrayElements(queryArray, queryElements, JNI_ABORT);
    return result;
}

static inline float bicubicKeysWeight(float x) {
    const float a = -0.5f;
    if (x < 0.0f) x = -x;
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

/**
 * PIL-exact separable Catmull-Rom (BICUBIC, a=-0.5) shortest-edge resize + center crop +
 * CLIP CHW float32 normalization directly from Android ARGB_8888 pixels.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_pokedex_animal_ml_SimilarityEngine_nativePreprocessBicubic(
    JNIEnv* env,
    jobject /* thiz */,
    jintArray argbPixels,
    jint srcW,
    jint srcH,
    jint targetSize,
    jfloatArray meanArr,
    jfloatArray stdArr,
    jfloatArray outChw
) {
    if (srcW <= 0 || srcH <= 0 || targetSize <= 0) return JNI_FALSE;

    jint* pixels = env->GetIntArrayElements(argbPixels, nullptr);
    jfloat* mean = env->GetFloatArrayElements(meanArr, nullptr);
    jfloat* stdVal = env->GetFloatArrayElements(stdArr, nullptr);
    jfloat* out = env->GetFloatArrayElements(outChw, nullptr);
    if (!pixels || !mean || !stdVal || !out) {
        if (pixels) env->ReleaseIntArrayElements(argbPixels, pixels, JNI_ABORT);
        if (mean) env->ReleaseFloatArrayElements(meanArr, mean, JNI_ABORT);
        if (stdVal) env->ReleaseFloatArrayElements(stdArr, stdVal, JNI_ABORT);
        if (out) env->ReleaseFloatArrayElements(outChw, out, JNI_ABORT);
        return JNI_FALSE;
    }

    const int minDim = std::min(static_cast<int>(srcW), static_cast<int>(srcH));
    const double scale = static_cast<double>(targetSize) / minDim;
    const int sw = std::max(static_cast<int>(llround(srcW * scale)), static_cast<int>(targetSize));
    const int sh = std::max(static_cast<int>(llround(srcH * scale)), static_cast<int>(targetSize));
    const int x0 = (sw - targetSize) / 2;
    const int y0 = (sh - targetSize) / 2;

    const double fscaleX = static_cast<double>(srcW) / sw;
    const double supX = (fscaleX >= 1.0) ? (2.0 * fscaleX) : 2.0;
    const double invScaleX = (fscaleX >= 1.0) ? (1.0 / fscaleX) : 1.0;

    // Precompute horizontal filter taps only for the [x0, x0 + targetSize) center strip
    const int maxTapsX = static_cast<int>(ceil(2.0 * supX)) + 2;
    std::vector<int> xStarts(targetSize), xCounts(targetSize);
    std::vector<float> xWeights(targetSize * maxTapsX, 0.0f);
    for (int dx = 0; dx < targetSize; ++dx) {
        const double center = (x0 + dx + 0.5) * fscaleX;
        int xmin = std::max(0, static_cast<int>(floor(center - supX + 0.5)));
        int xmax = std::min(static_cast<int>(srcW), static_cast<int>(ceil(center + supX + 0.5)));
        xStarts[dx] = xmin;
        xCounts[dx] = xmax - xmin;
        float wsum = 0.0f;
        for (int k = 0; k < xCounts[dx]; ++k) {
            float w = bicubicKeysWeight(static_cast<float>(((xmin + k + 0.5) - center) * invScaleX));
            xWeights[dx * maxTapsX + k] = w;
            wsum += w;
        }
        if (wsum != 0.0f) {
            const float inv = 1.0f / wsum;
            for (int k = 0; k < xCounts[dx]; ++k) xWeights[dx * maxTapsX + k] *= inv;
        }
    }

    // Horizontal pass -> temp [srcH * targetSize * 3]
    std::vector<float> horiz(static_cast<size_t>(srcH) * targetSize * 3);
    for (int sy = 0; sy < srcH; ++sy) {
        const jint* srcRow = pixels + static_cast<size_t>(sy) * srcW;
        float* dstRow = horiz.data() + static_cast<size_t>(sy) * targetSize * 3;
        for (int dx = 0; dx < targetSize; ++dx) {
            const int xs = xStarts[dx];
            const int xc = xCounts[dx];
            const float* kw = &xWeights[dx * maxTapsX];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < xc; ++k) {
                const uint32_t px = static_cast<uint32_t>(srcRow[xs + k]);
                const float w = kw[k];
                r += ((px >> 16) & 0xFF) * w;
                g += ((px >> 8) & 0xFF) * w;
                b += (px & 0xFF) * w;
            }
            dstRow[dx * 3 + 0] = std::min(255.0f, std::max(0.0f, r));
            dstRow[dx * 3 + 1] = std::min(255.0f, std::max(0.0f, g));
            dstRow[dx * 3 + 2] = std::min(255.0f, std::max(0.0f, b));
        }
    }

    // Vertical pass + CLIP normalize directly into CHW output
    const double fscaleY = static_cast<double>(srcH) / sh;
    const double supY = (fscaleY >= 1.0) ? (2.0 * fscaleY) : 2.0;
    const double invScaleY = (fscaleY >= 1.0) ? (1.0 / fscaleY) : 1.0;
    const int maxTapsY = static_cast<int>(ceil(2.0 * supY)) + 2;
    std::vector<float> kwY(maxTapsY);

    const float m0 = mean[0], m1 = mean[1], m2 = mean[2];
    const float s0 = 1.0f / (255.0f * stdVal[0]);
    const float s1 = 1.0f / (255.0f * stdVal[1]);
    const float s2 = 1.0f / (255.0f * stdVal[2]);
    const float m0OverS0 = m0 / stdVal[0];
    const float m1OverS1 = m1 / stdVal[1];
    const float m2OverS2 = m2 / stdVal[2];
    const int planeSize = targetSize * targetSize;

    for (int dy = 0; dy < targetSize; ++dy) {
        const double center = (y0 + dy + 0.5) * fscaleY;
        int ymin = std::max(0, static_cast<int>(floor(center - supY + 0.5)));
        int ymax = std::min(static_cast<int>(srcH), static_cast<int>(ceil(center + supY + 0.5)));
        int yc = ymax - ymin;
        float wsum = 0.0f;
        for (int k = 0; k < yc; ++k) {
            float w = bicubicKeysWeight(static_cast<float>(((ymin + k + 0.5) - center) * invScaleY));
            kwY[k] = w;
            wsum += w;
        }
        if (wsum != 0.0f) {
            const float inv = 1.0f / wsum;
            for (int k = 0; k < yc; ++k) kwY[k] *= inv;
        }

        for (int dx = 0; dx < targetSize; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < yc; ++k) {
                const float* p = horiz.data() + (static_cast<size_t>(ymin + k) * targetSize + dx) * 3;
                const float w = kwY[k];
                r += p[0] * w;
                g += p[1] * w;
                b += p[2] * w;
            }
            r = std::min(255.0f, std::max(0.0f, r));
            g = std::min(255.0f, std::max(0.0f, g));
            b = std::min(255.0f, std::max(0.0f, b));
            const int dstIdx = dy * targetSize + dx;
            out[0 * planeSize + dstIdx] = r * s0 - m0OverS0;
            out[1 * planeSize + dstIdx] = g * s1 - m1OverS1;
            out[2 * planeSize + dstIdx] = b * s2 - m2OverS2;
        }
    }

    env->ReleaseIntArrayElements(argbPixels, pixels, JNI_ABORT);
    env->ReleaseFloatArrayElements(meanArr, mean, JNI_ABORT);
    env->ReleaseFloatArrayElements(stdArr, stdVal, JNI_ABORT);
    env->ReleaseFloatArrayElements(outChw, out, 0);
    return JNI_TRUE;
}

