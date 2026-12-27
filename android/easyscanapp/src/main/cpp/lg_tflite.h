#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Optional per-call outputs extracted directly from LighterGlue v4's [K x K]
// assignment matrix already in RAM (zero extra NPU MACs).
typedef struct LgMatchMatrixExtras {
  float* scores;         // Optional [maxPairs]: top-1 match score p1 (sorted descending with pairs)
  float* margins;        // Optional [maxPairs]: p1 - max(row_p2, col_p2) >= 0 (sorted with pairs)
  int* alt_idx1;         // Optional [n0]: runner-up kp1 index for each i0 when row_p2 >= 0.04, else -1
  float* alt_score;      // Optional [n0]: runner-up score row_p2 for each i0 when >= 0.04, else 0.0f
  float* matchability0;  // Optional [n0]: row marginal matchability sum_j max(0, P[i, j]) per kp0
  int alt_cap;           // Capacity of alt_idx1 / alt_score / matchability0 (0 => assume >= n0)
} LgMatchMatrixExtras;

int sp_lightglue_init(const char* libDir, const char* modelPath);
int sp_lightglue_ready(void);
int sp_lightglue_max_kp(void);
int sp_lightglue_match(const float* kp0, const float* desc0, int n0,
                       const float* kp1, const float* desc1, int n1,
                       int* pairs, int maxPairs);
int sp_lightglue_match_rich(const float* kp0, const float* desc0, int n0,
                            const float* kp1, const float* desc1, int n1,
                            int* pairs, float* outScores, int maxPairs,
                            LgMatchMatrixExtras* extras);
int sp_lightglue_try_match_scored(const float* kp0, const float* desc0, int n0,
                                  const float* kp1, const float* desc1, int n1,
                                  float scoreThresh, int* pairs, float* outScores,
                                  int maxPairs);
int sp_lightglue_wait_match_scored(const float* kp0, const float* desc0, int n0,
                                   const float* kp1, const float* desc1, int n1,
                                   float scoreThresh, int* pairs, float* outScores,
                                   int maxPairs);
int sp_lightglue_wait_match_rich(const float* kp0, const float* desc0, int n0,
                                 const float* kp1, const float* desc1, int n1,
                                 float scoreThresh, int* pairs, float* outScores,
                                 int maxPairs, LgMatchMatrixExtras* extras);
float sp_lightglue_last_avg_score(void);
void sp_lightglue_set_vio_threshold(float v);
void sp_lightglue_set_loop_threshold(float v);
void sp_lightglue_close(void);

void sp_npu_vio_vis_set_busy(int busy);
int sp_npu_vio_vis_is_busy(void);

int sp_loop_lightglue_init(const char* libDir, const char* modelPath);
int sp_loop_lightglue_ready(void);
int sp_loop_lightglue_match_scored(const float* kp0, const float* desc0, int n0,
                                   const float* kp1, const float* desc1, int n1,
                                   float scoreThresh, int* pairs, float* outScores,
                                   int maxPairs);
int sp_loop_lightglue_try_match_scored(const float* kp0, const float* desc0, int n0,
                                       const float* kp1, const float* desc1, int n1,
                                       float scoreThresh, int* pairs, float* outScores,
                                       int maxPairs);
int sp_loop_lightglue_match(const float* kp0, const float* desc0, int n0,
                            const float* kp1, const float* desc1, int n1,
                            int* pairs, int maxPairs);
void sp_loop_lightglue_close(void);

#ifdef __cplusplus
}  // extern "C"

using MatchMatrixExtras = LgMatchMatrixExtras;
#endif
