# Analytical cost of compact historical keys

Analytical storage and two similarity products for one request per path.

Each history ends with 4,096 local keys, including the 256 scored positions. A key or center has 640 BF16 coordinates. Each dot product costs 640 multiply-accumulates (MACs). Count 258 address queries including two lag rows and 256 opportunity queries independently, even when both use the same keys. Ratios divide a path's count by RA at the same length.

- RA uses exact keys for both products. RL restricts both to local keys. D keeps exact full addresses and local opportunities.
- Time and Cluster use 384 historical centers at 16K. Each older position carries a packed two-bit selector and one surprise byte. TimeAll and ClusterAll also use the centers for opportunities. Grouped methods have equal counted work.
- Global uses one historical mean vector, one surprise byte per older position, no selectors and local opportunities.

Logical score cells include masked entries. Visible pairs sum the strictly earlier positions for the 256 targets, excluding the two lag queries. FP32 figures illustrate a full address buffer and one of eight 32-row opportunity blocks. Keep these separate from the retained payload.

## Reference geometry at 16,384 positions

The older segment has 12,288 positions. Time and Cluster use one center per 32 older positions.

Every path keeps 65,536 ID bytes, including 49,152 older ID bytes, and 5,242,880 local BF16 key bytes. The older archive adds its BF16 vectors, packed selectors and surprise bytes. The retained total counts each buffer once.

**Retained payload in bytes**

| Path | Old vectors | Old BF16 | Selectors | Surprise | Archive | Archive / RA | Retained | Retained / RA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RA | 12,288 | 15,728,640 | 0 | 0 | 15,728,640 | 1.000000 | 21,037,056 | 1.000000 |
| RL | 0 | 0 | 0 | 0 | 0 | 0.000000 | 5,308,416 | 0.252336 |
| D | 12,288 | 15,728,640 | 0 | 0 | 15,728,640 | 1.000000 | 21,037,056 | 1.000000 |
| Time / Cluster | 384 | 491,520 | 3,072 | 12,288 | 506,880 | 0.032227 | 5,815,296 | 0.276431 |
| TimeAll / ClusterAll | 384 | 491,520 | 3,072 | 12,288 | 506,880 | 0.032227 | 5,815,296 | 0.276431 |
| Global | 1 | 1,280 | 0 | 12,288 | 13,568 | 0.000863 | 5,321,984 | 0.252981 |

**Independent similarity products**

| Path | Address dots | Address MACs | Opportunity dots | Opportunity MACs | Total MACs | Total / RA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA | 4,227,072 | 2,705,326,080 | 4,194,304 | 2,684,354,560 | 5,389,680,640 | 1.000000 |
| RL | 1,056,768 | 676,331,520 | 1,048,576 | 671,088,640 | 1,347,420,160 | 0.250000 |
| D | 4,227,072 | 2,705,326,080 | 1,048,576 | 671,088,640 | 3,376,414,720 | 0.626459 |
| Time / Cluster | 1,155,840 | 739,737,600 | 1,048,576 | 671,088,640 | 1,410,826,240 | 0.261764 |
| TimeAll / ClusterAll | 1,155,840 | 739,737,600 | 1,146,880 | 734,003,200 | 1,473,740,800 | 0.273438 |
| Global | 1,057,026 | 676,496,640 | 1,048,576 | 671,088,640 | 1,347,585,280 | 0.250031 |

**Position scores after expansion**

| Path | Address cells | Address FP32 bytes | Opportunity cells | One 32-row block in FP32 bytes | Visible address pairs | Visible opportunity pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA / TimeAll / ClusterAll | 4,227,072 | 16,908,288 | 4,194,304 | 2,097,152 | 4,161,408 | 4,161,408 |
| RL | 1,056,768 | 4,227,072 | 1,048,576 | 524,288 | 1,015,680 | 1,015,680 |
| D / Time / Cluster / Global | 4,227,072 | 16,908,288 | 1,048,576 | 524,288 | 4,161,408 | 1,015,680 |

## Analytical extrapolation at 262,144 positions

The older segment has 258,048 positions. Time and Cluster use one center per 32 older positions.

Every path keeps 1,048,576 ID bytes, including 1,032,192 older ID bytes, and 5,242,880 local BF16 key bytes. The older archive adds its BF16 vectors, packed selectors and surprise bytes. The retained total counts each buffer once.

**Retained payload in bytes**

| Path | Old vectors | Old BF16 | Selectors | Surprise | Archive | Archive / RA | Retained | Retained / RA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RA | 258,048 | 330,301,440 | 0 | 0 | 330,301,440 | 1.000000 | 336,592,896 | 1.000000 |
| RL | 0 | 0 | 0 | 0 | 0 | 0.000000 | 6,291,456 | 0.018692 |
| D | 258,048 | 330,301,440 | 0 | 0 | 330,301,440 | 1.000000 | 336,592,896 | 1.000000 |
| Time / Cluster | 8,064 | 10,321,920 | 64,512 | 258,048 | 10,644,480 | 0.032227 | 16,935,936 | 0.050316 |
| TimeAll / ClusterAll | 8,064 | 10,321,920 | 64,512 | 258,048 | 10,644,480 | 0.032227 | 16,935,936 | 0.050316 |
| Global | 1 | 1,280 | 0 | 258,048 | 259,328 | 0.000785 | 6,550,784 | 0.019462 |

**Independent similarity products**

| Path | Address dots | Address MACs | Opportunity dots | Opportunity MACs | Total MACs | Total / RA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA | 67,633,152 | 43,285,217,280 | 67,108,864 | 42,949,672,960 | 86,234,890,240 | 1.000000 |
| RL | 1,056,768 | 676,331,520 | 1,048,576 | 671,088,640 | 1,347,420,160 | 0.015625 |
| D | 67,633,152 | 43,285,217,280 | 1,048,576 | 671,088,640 | 43,956,305,920 | 0.509728 |
| Time / Cluster | 3,137,280 | 2,007,859,200 | 1,048,576 | 671,088,640 | 2,678,947,840 | 0.031066 |
| TimeAll / ClusterAll | 3,137,280 | 2,007,859,200 | 3,112,960 | 1,992,294,400 | 4,000,153,600 | 0.046387 |
| Global | 1,057,026 | 676,496,640 | 1,048,576 | 671,088,640 | 1,347,585,280 | 0.015627 |

**Position scores after expansion**

| Path | Address cells | Address FP32 bytes | Opportunity cells | One 32-row block in FP32 bytes | Visible address pairs | Visible opportunity pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA / TimeAll / ClusterAll | 67,633,152 | 270,532,608 | 67,108,864 | 33,554,432 | 67,075,968 | 67,075,968 |
| RL | 1,056,768 | 4,227,072 | 1,048,576 | 524,288 | 1,015,680 | 1,015,680 |
| D / Time / Cluster / Global | 67,633,152 | 270,532,608 | 1,048,576 | 524,288 | 67,075,968 | 1,015,680 |

## Analytical extrapolation at 524,288 positions

The older segment has 520,192 positions. Time and Cluster use one center per 32 older positions.

Every path keeps 2,097,152 ID bytes, including 2,080,768 older ID bytes, and 5,242,880 local BF16 key bytes. The older archive adds its BF16 vectors, packed selectors and surprise bytes. The retained total counts each buffer once.

**Retained payload in bytes**

| Path | Old vectors | Old BF16 | Selectors | Surprise | Archive | Archive / RA | Retained | Retained / RA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RA | 520,192 | 665,845,760 | 0 | 0 | 665,845,760 | 1.000000 | 673,185,792 | 1.000000 |
| RL | 0 | 0 | 0 | 0 | 0 | 0.000000 | 7,340,032 | 0.010903 |
| D | 520,192 | 665,845,760 | 0 | 0 | 665,845,760 | 1.000000 | 673,185,792 | 1.000000 |
| Time / Cluster | 16,256 | 20,807,680 | 130,048 | 520,192 | 21,457,920 | 0.032227 | 28,797,952 | 0.042779 |
| TimeAll / ClusterAll | 16,256 | 20,807,680 | 130,048 | 520,192 | 21,457,920 | 0.032227 | 28,797,952 | 0.042779 |
| Global | 1 | 1,280 | 0 | 520,192 | 521,472 | 0.000783 | 7,861,504 | 0.011678 |

**Independent similarity products**

| Path | Address dots | Address MACs | Opportunity dots | Opportunity MACs | Total MACs | Total / RA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA | 135,266,304 | 86,570,434,560 | 134,217,728 | 85,899,345,920 | 172,469,780,480 | 1.000000 |
| RL | 1,056,768 | 676,331,520 | 1,048,576 | 671,088,640 | 1,347,420,160 | 0.007812 |
| D | 135,266,304 | 86,570,434,560 | 1,048,576 | 671,088,640 | 87,241,523,200 | 0.505837 |
| Time / Cluster | 5,250,816 | 3,360,522,240 | 1,048,576 | 671,088,640 | 4,031,610,880 | 0.023376 |
| TimeAll / ClusterAll | 5,250,816 | 3,360,522,240 | 5,210,112 | 3,334,471,680 | 6,694,993,920 | 0.038818 |
| Global | 1,057,026 | 676,496,640 | 1,048,576 | 671,088,640 | 1,347,585,280 | 0.007813 |

**Position scores after expansion**

| Path | Address cells | Address FP32 bytes | Opportunity cells | One 32-row block in FP32 bytes | Visible address pairs | Visible opportunity pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RA / TimeAll / ClusterAll | 135,266,304 | 541,065,216 | 134,217,728 | 67,108,864 | 134,184,832 | 134,184,832 |
| RL | 1,056,768 | 4,227,072 | 1,048,576 | 524,288 | 1,015,680 | 1,015,680 |
| D / Time / Cluster / Global | 135,266,304 | 541,065,216 | 1,048,576 | 524,288 | 134,184,832 | 1,015,680 |

## Sensitivity to the number of centers

If the older segment keeps exactly 384 centers at longer lengths, the matrix products stay at their 16K counts. The packed selectors, surprise bytes, ID tape and expanded score cells still grow with history length. This alternative assumes the grouping changes to fit that fixed count.

| Path | Positions | Archive bytes | Retained bytes | Total MACs | Total / RA |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time / Cluster | 262,144 | 814,080 | 7,105,536 | 1,410,826,240 | 0.016360 |
| TimeAll / ClusterAll | 262,144 | 814,080 | 7,105,536 | 1,473,740,800 | 0.017090 |
| Time / Cluster | 524,288 | 1,141,760 | 8,481,792 | 1,410,826,240 | 0.008180 |
| TimeAll / ClusterAll | 524,288 | 1,141,760 | 8,481,792 | 1,473,740,800 | 0.008545 |

## Limits

- All paths retain the entire uint32 ID tape. The archive column excludes IDs.
- Building compressed keys still needs earlier neural states and surprise computation. Center construction, selection and packing are outside these MACs.
- The compressed address pass still scans all earlier positions. The All variants also expand opportunity scores across the entire history.
- The counts exclude scalar expansion, masking, aggregation, lexical indexing, projections, vocabulary work, weights, model state and allocator overhead.
- These figures establish neither peak memory nor inference speed or quality.
