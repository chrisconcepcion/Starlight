#include "runtime/tp2/media_ledger.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <vector>

using starlight::runtime::tp2::kMediaLedgerBase;
using starlight::runtime::tp2::MediaLedgerItem;
using starlight::runtime::tp2::media_ledger_tokens;

namespace {
int g_fail = 0;
#define EXPECT(cond, ...)                                                \
    do {                                                                 \
        if (!(cond)) {                                                   \
            ++g_fail;                                                    \
            std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);  \
            std::printf(__VA_ARGS__);                                    \
            std::printf("\n");                                           \
        }                                                                \
    } while (0)

std::vector<int> ledger(const std::vector<int>& ids, const std::vector<MediaLedgerItem>& items) {
    return media_ledger_tokens(ids, items);
}

constexpr int kPlaceholder = 248056;

std::size_t lcp(const std::vector<int>& a, const std::vector<int>& b) {
    std::size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) { ++i; }
    return i;
}

std::vector<int> make_ids(std::size_t before, std::size_t columns, std::size_t after) {
    std::vector<int> ids;
    for (std::size_t i = 0; i < before; ++i) { ids.push_back(100 + static_cast<int>(i)); }
    for (std::size_t i = 0; i < columns; ++i) { ids.push_back(kPlaceholder); }
    for (std::size_t i = 0; i < after; ++i) { ids.push_back(5000 + static_cast<int>(i)); }
    return ids;
}

MediaLedgerItem make_item(std::uint8_t digest_byte, std::size_t begin, std::size_t columns, std::int32_t h = 28,
                          std::int32_t w = 28, std::uint8_t modality = 0) {
    MediaLedgerItem item;
    item.digest.fill(digest_byte);
    item.modality = modality;
    item.grid_t = 1;
    item.grid_h = h;
    item.grid_w = w;
    item.spans.emplace_back(begin, columns);
    return item;
}
}

int main() {
    {
        const std::vector<int> ids = make_ids(10, 0, 5);
        const std::vector<int> led = ledger(ids, {});
        EXPECT(led == ids, "text ledger differs from the ids");
    }

    const std::vector<int> ids_a = make_ids(10, 16, 5);
    const std::vector<MediaLedgerItem> pic_a = {make_item(0xA1, 10, 16)};
    const std::vector<int> ledger_a = ledger(ids_a, pic_a);
    {
        EXPECT(ledger_a.size() == ids_a.size(), "length changed");
        for (std::size_t i = 0; i < ids_a.size(); ++i) {
            const bool in_pic = i >= 10 && i < 26;
            if (in_pic) {
                EXPECT(ledger_a[i] >= kMediaLedgerBase, "column %zu kept a real id %d", i, ledger_a[i]);
                EXPECT(ledger_a[i] != kPlaceholder, "column %zu is still the placeholder", i);
            } else {
                EXPECT(ledger_a[i] == ids_a[i], "text id %zu changed", i);
            }
        }
        std::set<int> distinct(ledger_a.begin() + 10, ledger_a.begin() + 26);
        EXPECT(distinct.size() == 16, "only %zu distinct pseudo ids among 16 columns", distinct.size());
    }

    {
        constexpr int kMaxRealId = 262144;
        EXPECT(kMediaLedgerBase > kMaxRealId, "the pseudo range overlaps the vocabulary");
        EXPECT(kMediaLedgerBase > 0 && (kMediaLedgerBase | 0x3FFFFFFF) > 0, "pseudo ids must stay positive in int32");
    }

    {
        const std::vector<int> ids_b = make_ids(10, 16, 40);
        const std::vector<int> ledger_b = ledger(ids_b, pic_a);
        EXPECT(lcp(ledger_a, ledger_b) == ids_a.size(), "next turn matched %zu of %zu", lcp(ledger_a, ledger_b),
               ids_a.size());
        const std::vector<int> ids_c = make_ids(30, 16, 5);
        const std::vector<int> ledger_c = ledger(ids_c, {make_item(0xA1, 30, 16)});
        for (std::size_t i = 0; i < 16; ++i) {
            EXPECT(ledger_c[30 + i] == ledger_a[10 + i], "column %zu moved with the picture's position", i);
        }
    }

    {
        const struct { const char* what; MediaLedgerItem item; } others[] = {
            {"another picture (digest)", make_item(0xA2, 10, 16)},
            {"another grid", make_item(0xA1, 10, 16, 32, 28)},
            {"another grid (width)", make_item(0xA1, 10, 16, 28, 32)},
            {"another modality", make_item(0xA1, 10, 16, 28, 28, 1)},
        };
        MediaLedgerItem resampled = make_item(0xA1, 10, 16);
        resampled.timestamps = {0.0, 0.5};
        MediaLedgerItem resampled2 = make_item(0xA1, 10, 16);
        resampled2.timestamps = {0.0, 1.0};
        EXPECT(lcp(ledger(ids_a, {resampled}), ledger(ids_a, {resampled2})) == 10,
               "two samplings of one video shared ledger ids");
        for (const auto& o : others) {
            const std::vector<int> ledger_o = ledger(ids_a, {o.item});
            EXPECT(lcp(ledger_a, ledger_o) == 10, "%s: matched %zu (must stop at the first picture column, 10)", o.what,
                   lcp(ledger_a, ledger_o));
        }
    }

    {
        EXPECT(lcp(ledger_a, ids_a) == 10, "text vs picture ledger matched %zu (must be 10)", lcp(ledger_a, ids_a));
        std::vector<int> plain = ids_a;
        for (std::size_t i = 10; i < 26; ++i) { plain[i] = 777; }
        EXPECT(lcp(ledger_a, plain) == 10, "text with other ids matched %zu", lcp(ledger_a, plain));
    }

    {
        MediaLedgerItem video;
        video.digest.fill(0xB7);
        video.modality = 1;
        video.grid_t = 2;
        video.grid_h = 28;
        video.grid_w = 28;
        video.spans.emplace_back(4, 6);
        video.spans.emplace_back(14, 6);
        const std::vector<int> ids = make_ids(4, 6, 4);
        std::vector<int> ids2 = ids;
        for (std::size_t i = 0; i < 6; ++i) { ids2.push_back(kPlaceholder); }
        const std::vector<int> led = ledger(ids2, {video});
        EXPECT(led[4] >= kMediaLedgerBase && led[14] >= kMediaLedgerBase, "video spans not rewritten");
        EXPECT(led[4] != led[14], "second frame's first column equals the first frame's");
        std::set<int> distinct;
        for (std::size_t i = 4; i < 10; ++i) { distinct.insert(led[i]); }
        for (std::size_t i = 14; i < 20; ++i) { distinct.insert(led[i]); }
        EXPECT(distinct.size() == 12, "only %zu distinct ids among the 12 video columns", distinct.size());
    }

    {
        std::vector<int> ids = make_ids(4, 8, 6);
        for (std::size_t i = 0; i < 8; ++i) { ids.push_back(kPlaceholder); }
        ids.push_back(9000);
        const auto first = make_item(0xC1, 4, 8);
        const auto second = make_item(0xC2, 18, 8);
        const auto second_other = make_item(0xC3, 18, 8);
        const std::vector<int> l1 = ledger(ids, {first, second});
        const std::vector<int> l2 = ledger(ids, {first, second_other});
        EXPECT(lcp(l1, l2) == 18, "second picture swapped: matched %zu (must be 18)", lcp(l1, l2));
        const std::vector<int> l3 = ledger(ids, {make_item(0xC4, 4, 8), second});
        EXPECT(lcp(l1, l3) == 4, "first picture swapped: matched %zu (must be 4)", lcp(l1, l3));
    }

    {
        bool threw = false;
        try {
            (void)ledger(make_ids(4, 4, 0), {make_item(0xD1, 6, 4)});
        } catch (const std::invalid_argument&) { threw = true; }
        EXPECT(threw, "an out-of-range span was accepted");
    }

    if (g_fail != 0) {
        std::printf("test_tp2_media_ledger: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("test_tp2_media_ledger: PASS\n");
    return 0;
}
