/* 浏览器专用入口：从内存字节数组加载权重（不用文件系统/fopen）。
   与 td_load_weights_slot 逻辑一致，只是数据来源改为 JS fetch 喂入的字节。 */
#include "../../learned_leaf_exp/v3_1_opt/td_v31.c"

int td_load_weights_from_memory(const unsigned char *data, int len, int slot) {
    if (slot < 0 || slot >= MAX_ENSEMBLE) return -3;
    if (!data || len < (int)sizeof(ModelFileV3)) return -2;
    ModelFileV3 mf;
    memcpy(&mf, data, sizeof(mf));
    if (mf.magic != 0x554E5433U || mf.n_weights != TOTAL_WEIGHTS) return -2;
    memcpy(MODELS[slot], mf.w, sizeof(MODELS[slot]));
    rebuild_avg_weights();
    return 0;
}
