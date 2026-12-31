#pragma once
#include <cstdint>

namespace cordite::hub {
inline constexpr char repo[] = "johnthenerd/Qwen4-35B-A3B-QAT-HAWQ-BF16-Engrams";
inline constexpr char revision[] = "bcbf07feb0229dd249da9a62db4a44a0dc90244f";
struct Asset {
    const char *name;
    uint64_t size;
    const char *sha256;
    const char *git_id = nullptr;
};
// Git blobs use their Git object ID as the cache key. LFS blobs use SHA-256.
inline constexpr Asset assets[] = {
    {"BF16-LICENSE", 11544, "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
     "f938136e3adacfd92be087f6e113b5d6d97f678f"},
    {"LICENSE", 15083, "519f3d61241ec2e49a163e8dd02d50ddf08d4615e0d0237a7fe1b40ae5991767",
     "28a8b116083153df4ecd543091c8229eb9bc9a4f"},
    {"LICENSE-UPSTREAM", 11544, "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
     "f938136e3adacfd92be087f6e113b5d6d97f678f"},
    {"README.md", 2859, "84120a1f3a0132b45eeab4c632dfe1d1f576acececf305911b43e57dda5f333b",
     "078870522076be97f3eb6831b71a61f333e0fa6f"},
    {"config.json", 19378, "838d6f3b62ca9deea56aeaad8b8622fd08ce8e58e6059cf1081a540b569a058f",
     "3102231aa642879a975bc688143dc3f68cbabf15"},
    {"model-00001-of-00015.safetensors", 4905645632, "dee1b654914f2767fde40d164c058f8a286edd8dabac58bc89e31e9af81e1065"},
    {"model-00002-of-00015.safetensors", 4695462144, "0c12dec9a2bfe238dd43a78892bdaab0645107b0bd7a14eef22db8f06b3a20a8"},
    {"model-00003-of-00015.safetensors", 4838044136, "ea91ca671b81c9a43e56095e2589aaa8ae82b7b7a49667496080c06ff583f03e"},
    {"model-00004-of-00015.safetensors", 4840314152, "d503fc45ac2c0ffd96fee55c07e717d907e71b763c185033e61a53547703cad8"},
    {"model-00005-of-00015.safetensors", 4999233120, "9dc2e9544fc740955abb19b3da4e3a2c8600bd99efd0498639da425c7773c668"},
    {"model-00006-of-00015.safetensors", 4713241704, "794dbbe6b985798eb8358ef28f0f1ed0d455351658681b734ad25068706fe7e4"},
    {"model-00007-of-00015.safetensors", 4800110064, "7bfc3e524da44a3629e77e5bca939f111dd21b1f8e7c4a1001e2f302c7996c3e"},
    {"model-00008-of-00015.safetensors", 4800110072, "f237bde09e512447b1127d5e99e5431756e21c6325409d7d8c5c32bc58ddf5e7"},
    {"model-00009-of-00015.safetensors", 4800110072, "7ade520fc588fe3e4124cdf46383685a47f4e87e9465256fb40fde60c00c4a69"},
    {"model-00010-of-00015.safetensors", 4800110072, "ad84a1005e612a405c9e073bab55606da95aba7050d97539ed751ac93137f031"},
    {"model-00011-of-00015.safetensors", 4800110072, "89936edde91037cfa8cb1bc8481b6cd888ff86f4bce52e3a9df834d9203c6770"},
    {"model-00012-of-00015.safetensors", 4800110072, "bb715da89271ee5f538ad612b05ef2875560518b2525bf529c982c267dcd40f4"},
    {"model-00013-of-00015.safetensors", 4800110080, "410d1917ac87db7b786bf4186b8a8f5e9c38da9e7b3971d416d8bce13939644b"},
    {"model-00014-of-00015.safetensors", 4800110080, "d932d6ca3f35a8a3cc1d03652cccc7c9cadcdc7a7f87a2e662635fc66f67d352"},
    {"model-00015-of-00015.safetensors", 320007480, "66b4da14bddfd30854d62bce5b01c28e510ac289d35812a8e01a8c625d2e07ac"},
    {"model.safetensors.index.json", 3597672, "5f4b5e92149b0273401c9de04544096e40168e69b4a61cbd45c19200594cb413",
     "62576c601e71a71a4330e61eb2e5df809abe1137"},
    {"tiktoken.model", 4827458, "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"},
    {"tokenizer_config.json", 7334, "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
     "2b41c8b4e2d42db09607c728785cb5e2bb47b60a"},
};
} // namespace cordite::hub
