# CPU memory handling for the hierarchical reader

The hierarchical reader applies 20 additional layers to the clean prefix. A single measured pair of recipients requires many calls to these layers, including independent prefill checks on the first pair in each domain. Repeated operating system allocations can dominate the cost of the offline diagnostic.

I checked a change to the host allocator on a generated input. In each fresh process one H1 encoder layer read the same 4,096-position tensor 22 times, advancing the rotary offset and passing the recurrent state forward. The first two calls warmed up the process. All four runs used one CPU thread, no autocast parameter cache, the same generated input, and the same randomly initialized weights. A and B only change glibc allocator thresholds. Each setting uses one arena.

| Run | Mapping threshold | Trim threshold | Process seconds | System seconds | Minor page faults | Peak RSS, KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 512 KiB | 256 KiB | 5.754 | 2.856 | 820,753 | 774,628 |
| B | 32 MiB | 128 MiB | 3.804 | 0.183 | 27,663 | 821,520 |
| B | 32 MiB | 128 MiB | 3.798 | 0.115 | 67,009 | 821,836 |
| A | 512 KiB | 256 KiB | 5.891 | 2.843 | 784,758 | 777,772 |

The two executions of B used less CPU time and retained about 45 MiB more memory at the observed high point. All four digests of outputs and carry at calls 1 and 22 were `63cb5ef17a2a39b1d70c9e4435b4e174259efd11457c3b4a82d7a622b9940793`. Intermediate values were not hashed. Additional allocator headroom is useful for the offline H1 and H2 captures where host memory permits. This small check does not time a complete model, compare architectures or justify a modification to GPU training.

## Reproduce

Use the same CPU environment as the [training-history comparison](README.md) on a glibc host. Process RSS includes imports and setup. Wall time is sensitive to host sharing and is excluded. The precise digest depends on the build and machine.

~~~sh
export MALLOC_ARENA_MAX=1
for n in 524288 33554432 33554432 524288
do
    if [ "$n" = 524288 ]
    then t=262144
    else t=134217728
    fi
    MALLOC_MMAP_THRESHOLD_=$n MALLOC_TRIM_THRESHOLD_=$t python -B -m reader_transfer_131.allocator
done
~~~
