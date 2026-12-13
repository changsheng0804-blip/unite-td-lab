/* 浏览器专用入口（V4.1 冠军）：从内存字节数组加载 UNT4 权重（不用文件系统/fopen，
   且避免在栈上分配大结构体）。与 td_load_weights_slot 的 UNT4 分支逻辑一致，
   数据来源改为 JS fetch 喂入的字节；槽位/奖励模式/缩放处理与原生一致。
   冠军配置 V41_Hybrid31_ens4_gnorm：slot0 必须是 Score 文件（决定全局奖励模式），
   Surv 成员由 td_load_weights_slot 同款逻辑自动给 SCALE=8.33，JS 侧再显式设缩放覆盖。 */
#include <stddef.h>
#include "../../learned_leaf_exp/v4_train/td_v4_1.c"

int td_load_weights_from_memory(const unsigned char *data, int len, int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return -3;
    if (!data || len < (int)sizeof(ModelHeaderV4)) return -2;
    uint32_t magic = 0, n_base = 0, n_r = 0;
    float gamma = 0.992f;
    int32_t reward_mode = 0, use_r = 0, feat_v5 = 0;
    memcpy(&magic, data + offsetof(ModelHeaderV4, magic), sizeof(magic));
    if (magic != MAGIC_UNT4) return -4;
    memcpy(&n_base, data + offsetof(ModelHeaderV4, n_base_weights), sizeof(n_base));
    memcpy(&n_r, data + offsetof(ModelHeaderV4, n_r_weights), sizeof(n_r));
    memcpy(&gamma, data + offsetof(ModelHeaderV4, gamma), sizeof(gamma));
    memcpy(&reward_mode, data + offsetof(ModelHeaderV4, reward_mode), sizeof(reward_mode));
    memcpy(&use_r, data + offsetof(ModelHeaderV4, use_r_table), sizeof(use_r));
    memcpy(&feat_v5, data + offsetof(ModelHeaderV4, feat_v5), sizeof(feat_v5));
    if ((n_base != TOTAL_V4_WEIGHTS && n_base != TOTAL_V5_WEIGHTS) || n_r != R_TOTAL_WEIGHTS) return -2;
    if (len < (int)sizeof(ModelHeaderV4) + (int)(n_base + n_r) * (int)sizeof(float)) return -2;

    memset(MODELS[slot], 0, sizeof(MODELS[slot]));
    memset(R_MODELS[slot], 0, sizeof(R_MODELS[slot]));
    MODEL_SCALE[slot] = 1.0f;
    SLOT_REWARD_MODE[slot] = 0;
    SLOT_GAMMA[slot] = 0.992f;

    memcpy(MODELS[slot], data + sizeof(ModelHeaderV4), n_base * sizeof(float));
    memcpy(R_MODELS[slot], data + sizeof(ModelHeaderV4) + n_base * sizeof(float), R_TOTAL_WEIGHTS * sizeof(float));

    int is_v5 = (n_base == TOTAL_V5_WEIGHTS || feat_v5 != 0) ? 1 : 0;
    SLOT_REWARD_MODE[slot] = reward_mode;
    SLOT_GAMMA[slot] = gamma;
    if (slot == 0) {
        MODEL_REWARD_MODE = reward_mode;
        MODEL_USE_R_TABLE = use_r;
        MODEL_FEAT_V5 = is_v5;
    } else {
        if (is_v5) MODEL_FEAT_V5 = 1;
        if (MODEL_REWARD_MODE == 0 && reward_mode == 1) {
            MODEL_SCALE[slot] = (float)SCORE_PER_TURN_SCALE;
        } else if (MODEL_REWARD_MODE == 1 && reward_mode == 0) {
            MODEL_SCALE[slot] = (float)(1.0 / SCORE_PER_TURN_SCALE);
        }
    }
    rebuild_avg_weights();
    return 0;
}
