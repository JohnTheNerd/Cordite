// Isolated encoder timing and correctness checks.
int test_encode(const std::vector<Row> &rows, const FormatRows &ref, bool synthetic, bool managed) {
    check(cudaSetDevice(0));
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    require(free >= (950u << 20), "Insufficient free GPU memory");
    std::cout << "source encode rows " << rows.size() << " overflow " << ref.raw.size()
              << " spills " << ref.spills << std::endl;
    auto *input = reinterpret_cast<ushort4 *>(upload(rows, true));
    auto *slots = reinterpret_cast<uint32_t *>(upload(ref.old, true));
    auto *flags = upload(ref.extra, true);
    ushort4 *raw, *gpu_input;
    unsigned *cursor, *buffer;
    Bytes *staged_flags;
    Work *w;
    check(cudaMalloc(&w, count / 16 * sizeof(Work)));
    check(cudaMalloc(&cursor, sizeof(unsigned)));
    check(cudaMalloc(&raw, count * sizeof(Row)));
    check(cudaMalloc(&gpu_input, count * sizeof(Row)));
    check(cudaMalloc(&buffer, count * sizeof(Packed)));
    check(cudaMalloc(&staged_flags, count));
    cudaStream_t stream, inbound, copy;
    int least, greatest;
    check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    for (auto *s : {&stream, &inbound, &copy})
        check(cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, least));
    cudaEvent_t start, end, uploaded, ready, done;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    for (auto *e : {&uploaded, &ready, &done})
        check(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    Lookup d{};
    d.mapped = slots;
    d.raw = reinterpret_cast<uint32_t *>(raw);
    std::vector<Row> out(count);
    std::vector<Bytes> poison(count, 0x96), side(count);
    std::vector<Packed> invalid(count), packed(count);
    std::memset(invalid.data(), 0x6d, count * sizeof(Packed));
    for (int r = 0; r < (synthetic ? 1 : 13); ++r) {
        for (int k = 0; k < 4; ++k) {
            gate(managed);
            int mode = (k + r) % 4;
            check(cudaMemcpy(flags, poison.data(), count, cudaMemcpyDefault));
            check(cudaMemcpy(slots, invalid.data(), count * sizeof(Packed), cudaMemcpyDefault));
            check(cudaMemsetAsync(raw, 0x63, count * sizeof(Row), stream));
            check(cudaMemsetAsync(cursor, 0, sizeof(unsigned), stream));
            check(cudaEventRecord(start, stream));
            if (mode == 0) {
                encode_rows<true><<<count / 8, 256, 0, stream>>>(input, slots, flags, raw, cursor);
            } else {
                // Whole upload, then two tile sizes. Tiles own disjoint
                // storage. Each wait consumes the latest recorded event.
                unsigned tile = mode == 1 ? count : mode == 2 ? 16384 : 4096;
                check(cudaStreamWaitEvent(inbound, start, 0));
                for (unsigned pos = 0; pos < count; pos += tile) {
                    check(cudaMemcpyAsync(gpu_input + pos * 32, input + pos * 32, tile * sizeof(Row),
                                          cudaMemcpyHostToDevice, inbound));
                    check(cudaEventRecord(uploaded, inbound));
                    check(cudaStreamWaitEvent(stream, uploaded, 0));
                    encode_rows<false><<<tile / 8, 256, 0, stream>>>(
                        gpu_input + pos * 32, buffer + pos * 44, staged_flags + pos, raw, cursor);
                    check(cudaEventRecord(ready, stream));
                    check(cudaStreamWaitEvent(copy, ready, 0));
                    check(cudaMemcpyAsync(slots + pos * 44, buffer + pos * 44, tile * sizeof(Packed),
                                          cudaMemcpyDeviceToHost, copy));
                    check(cudaMemcpyAsync(flags + pos, staged_flags + pos, tile, cudaMemcpyDeviceToHost, copy));
                }
                check(cudaEventRecord(done, copy));
                check(cudaStreamWaitEvent(stream, done, 0));
            }
            check(cudaEventRecord(end, stream));
            check(cudaEventSynchronize(end));
            float ms;
            check(cudaEventElapsedTime(&ms, start, end));
            unsigned overflow;
            check(cudaMemcpy(&overflow, cursor, sizeof(unsigned), cudaMemcpyDeviceToHost));
            require(overflow == ref.raw.size(), "Wrong raw count");
            check(cudaMemsetAsync(w, 0xa5, count / 16 * sizeof(Work), stream));
            unpack<false, false><<<count / 8, 256, 0, stream>>>(d, flags, w, nullptr);
            check(cudaStreamSynchronize(stream));
            check(cudaMemcpy2D(out.data(), 4096, w->ple, sizeof(Work), 4096, count / 16, cudaMemcpyDeviceToHost));
            require(out == rows, "GPU round trip changed BF16 values");
            if (!r) {
                check(cudaMemcpy(packed.data(), slots, count * sizeof(Packed), cudaMemcpyDefault));
                check(cudaMemcpy(side.data(), flags, count, cudaMemcpyDefault));
                require(side == ref.extra, "Incorrect control bits");
                // Exception indices may differ because GPU allocation order varies.
                for (unsigned i = 0; i < count; ++i)
                    if (!(side[i] & 128) && ref.split[i] != packed[i])
                        throw std::runtime_error("Packed slot differs from CPU");
            }
            std::cout << "us " << mode << " " << count << " " << r << " " << ms * 1000 << "\n";
        }
    }
    check(cudaMemGetInfo(&free, &total));
    std::cout << "complete free_MiB " << (free >> 20) << std::endl;
    return 0;
}
