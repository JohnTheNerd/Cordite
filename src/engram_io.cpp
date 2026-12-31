#include "engram_io.hpp"
#ifdef CORDITE_URING
#include <fcntl.h>
#include <unistd.h>
#include <liburing.h>
#endif

namespace cordite {
struct EngramReader::Ring {
#ifdef CORDITE_URING
    io_uring queue{};
    bool initialized = false;
    bool direct;
    std::map<int, int> descriptors;

    Ring(bool direct, int depth) : direct(direct) {
        initialized = io_uring_queue_init(depth, &queue, 0) == 0;
    }
    ~Ring() {
        if (initialized)
            io_uring_queue_exit(&queue);
        for (auto [key, fd] : descriptors)
            if (fd >= 0)
                close(fd);
    }
    int descriptor(int fd) {
        if (!direct)
            return fd;
        auto [it, fresh] = descriptors.try_emplace(fd, -1);
        if (fresh) {
            // Reopen the same inode. Changing O_DIRECT on the shared descriptor
            // would also affect warmup, narrow lookups and unrelated tensors.
            auto path = "/proc/self/fd/" + std::to_string(fd);
            it->second = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        }
        return it->second;
    }
    bool read(std::span<Block> blocks) {
        for (auto &b : blocks) {
            int fd = descriptor(b.file->fd);
            auto *sqe = io_uring_get_sqe(&queue);
            if (fd < 0 || !sqe)
                return false;
            io_uring_prep_read(sqe, fd, b.data, b.bytes, b.offset);
            io_uring_sqe_set_data(sqe, &b);
        }
        size_t submitted = 0;
        while (submitted < blocks.size()) {
            int sent = io_uring_submit(&queue);
            if (sent <= 0)
                break;
            submitted += sent;
        }
        // Drain even a partially submitted batch before reusing any buffers.
        bool ok = submitted == blocks.size();
        for (size_t i = 0; i < submitted; ++i) {
            io_uring_cqe *cqe;
            int rc;
            do {
                rc = io_uring_wait_cqe(&queue, &cqe);
            } while (rc == -EINTR);
            if (rc)
                throw std::runtime_error("Cannot drain engram I/O queue");
            auto *b = static_cast<Block *>(io_uring_cqe_get_data(cqe));
            // A final sector may extend beyond EOF. All requested row bytes
            // must still be present.
            ok &= cqe->res == int(std::min<uint64_t>(b->bytes, b->file->length - b->offset));
            io_uring_cqe_seen(&queue, cqe);
        }
        return ok;
    }
#else
    bool initialized = false;
    Ring(bool, int) {}
    bool read(std::span<Block>) { return false; }
#endif
};

EngramReader::EngramReader(bool direct, int depth) : capacity(depth) {
    require(depth == EngramReader::depth || depth == max_depth, "Invalid engram I/O depth");
    blocks.reset(new Block[capacity]);
    ring = std::make_unique<Ring>(direct, capacity);
    if (!ring->initialized)
        ring.reset();
}
EngramReader::~EngramReader() {
    ring.reset();
}
bool EngramReader::read(int count) {
    require(count > 0 && count <= capacity, "Invalid engram I/O batch");
    if (!ring)
        return false;
    if (ring->read({blocks.get(), size_t(count)}))
        return true;
    // Unsupported direct I/O and short reads retry the complete batch.
    ring.reset();
    return false;
}
bool EngramReader::stream(const Fill &fill, const Consume &consume) {
#ifdef CORDITE_URING
    if (!ring)
        return false;
    auto &q = ring->queue;
    std::array<int, max_depth> free;
    for (int i = 0; i < capacity; ++i)
        free[i] = capacity - 1 - i;
    int available = capacity, live = 0;
    bool more = true, ok = true;
    std::exception_ptr error;
    // Refill in small groups to amortize submission without waiting for
    // stragglers. A slot belongs to the kernel until we see its own CQE.
    do {
        int queued = 0;
        try {
            while (more && ok && available) {
                int slot = free[available - 1];
                if (!fill(slot)) {
                    more = false;
                    break;
                }
                auto &b = blocks[slot];
                int fd = ring->descriptor(b.file->fd);
                auto *sqe = fd < 0 ? nullptr : io_uring_get_sqe(&q);
                if (!sqe) {
                    ok = false;
                    break;
                }
                io_uring_prep_read(sqe, fd, b.data, b.bytes, b.offset);
                io_uring_sqe_set_data(sqe, &b);
                --available;
                ++queued;
            }
        } catch (...) {
            error = std::current_exception();
            ok = false;
        }
        while (ok && queued) {
            int sent = io_uring_submit(&q);
            if (sent == -EINTR)
                continue;
            if (sent <= 0) {
                ok = false;
                break;
            }
            queued -= sent;
            live += sent;
        }
        if (!live)
            break;
        io_uring_cqe *cqe;
        int rc;
        do {
            rc = io_uring_wait_cqe_nr(&q, &cqe, std::min(live, 32));
        } while (rc == -EINTR);
        if (rc)
            throw std::runtime_error("Cannot drain streaming engram reads");
        unsigned head;
        int completed = 0;
        io_uring_for_each_cqe(&q, head, cqe) {
            auto *b = static_cast<Block *>(io_uring_cqe_get_data(cqe));
            int slot = int(b - blocks.get());
            ok &= cqe->res == int(std::min<uint64_t>(b->bytes, b->file->length - b->offset));
            if (ok) {
                try {
                    consume(slot);
                } catch (...) {
                    error = std::current_exception();
                    ok = false;
                }
            }
            free[available++] = slot;
            ++completed;
        }
        io_uring_cq_advance(&q, completed);
        live -= completed;
    } while (live || (ok && more));
    if (!ok)
        ring.reset();
    if (error)
        std::rethrow_exception(error);
    return ok;
#else
    return false;
#endif
}
} // namespace cordite
