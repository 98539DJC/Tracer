// NumPy computes the selection mask. This file only orders selected cells.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

struct Neighbors {
    std::array<int, 4> cells{};
    int count = 0;
};

extern "C" int nte_region_order(
    const float* scores, const std::uint8_t* valid, const std::uint8_t* selected,
    const std::int64_t* peaks, const std::int64_t* counts,
    int rows, int side, int stride, std::int64_t* packed
) {
    const int cells = side * side;
    std::vector<Neighbors> neighbors(cells);
    for (int i = 0; i < cells; ++i) {
        const int y = i / side, x = i % side;
        auto& nb = neighbors[i];
        if (y > 0) nb.cells[nb.count++] = i - side;
        if (x > 0) nb.cells[nb.count++] = i - 1;
        if (x + 1 < side) nb.cells[nb.count++] = i + 1;
        if (y + 1 < side) nb.cells[nb.count++] = i + side;
    }
    std::vector<std::uint8_t> region(cells), visited(cells);
    std::vector<int> order, stack, queue, parent(cells);
    order.reserve(cells);
    stack.reserve(cells * 4);
    queue.reserve(cells);

    for (int row = 0; row < rows; ++row) {
        if (counts[row] == 0) continue;
        const auto offset = static_cast<std::size_t>(row) * cells;
        const auto* score = scores + offset;
        const auto* allowed = valid + offset;
        const auto* keep = selected + offset;
        std::copy_n(keep, cells, region.begin());
        int region_count = static_cast<int>(counts[row]);

        auto visit = [&]() {
            std::fill(visited.begin(), visited.end(), 0);
            stack.clear();
            order.clear();
            stack.push_back(static_cast<int>(peaks[row]));
            while (!stack.empty()) {
                const int i = stack.back();
                stack.pop_back();
                if (visited[i]) continue;
                visited[i] = 1;
                order.push_back(i);
                const auto& nb = neighbors[i];
                std::array<int, 4> pending{};
                int count = 0;
                for (int j = 0; j < nb.count; ++j) {
                    const int cell = nb.cells[j];
                    if (region[cell] && !visited[cell]) pending[count++] = cell;
                }
                // Stack pops the highest score first, then prefers lower cell IDs.
                const auto before = [&](int a, int b) {
                    return score[a] == score[b] ? a > b : score[a] < score[b];
                };
                for (int j = 1; j < count; ++j) {
                    for (int k = j; k > 0 && before(pending[k], pending[k - 1]); --k) {
                        std::swap(pending[k], pending[k - 1]);
                    }
                }
                stack.insert(stack.end(), pending.begin(), pending.begin() + count);
            }
        };

        visit();
        while (static_cast<int>(order.size()) < region_count) {
            std::fill(parent.begin(), parent.end(), -1);
            queue.clear();
            for (int i = 0; i < cells; ++i) {
                if (visited[i]) queue.push_back(i);
            }
            int target = -1;
            for (std::size_t head = 0; head < queue.size(); ++head) {
                const int i = queue[head];
                if (region[i] && !visited[i]) {
                    target = i;
                    break;
                }
                const auto& nb = neighbors[i];
                for (int j = 0; j < nb.count; ++j) {
                    const int cell = nb.cells[j];
                    if (!visited[cell] && parent[cell] == -1 && allowed[cell]) {
                        parent[cell] = i;
                        queue.push_back(cell);
                    }
                }
            }
            if (target < 0) return row + 1;
            while (!visited[target]) {
                if (!region[target]) {
                    region[target] = 1;
                    ++region_count;
                }
                target = parent[target];
            }
            visit();
        }
        auto* result = packed + static_cast<std::size_t>(row) * stride;
        for (const int cell : order) {
            if (keep[cell]) *result++ = cell;
        }
    }
    return 0;
}
