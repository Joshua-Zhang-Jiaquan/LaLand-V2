# Copy alignment on a fresh development panel

[Mechanism and controls](../../../experiments/icml2027/cycle_three/README.md) · [Previous development cycle](../cycle-two/README.md)

## Initial qualification and storage failures

The first [verified aligned flat reader](initial-profile.json) recovered 20/20 English and 20/20 Chinese answers at 120 updates, with no exact answers after evidence removal. In [greedy CPU replay](initial-interventions.json) disabling alignment, memory or copying separately eliminated all correct answers. Disabling feedback preserved all 40 answers without a single change. This demonstrates a benefit of matching repeated text inside an already retrieved page on these 40 development probes. The benefit of iterative reading remains unproven. The linked diagnostic was 210/512. Text loss still rose from 6.9394 at 4K to 6.9450 at 16K.

The fixed-query profile also finished its transfer. Two concurrent workers completed training but failed to deliver intact endpoints. Neither incomplete result is eligible. Including the initial quota failure, direct mount failure, one successful hardware probe and these three allocations, cumulative scheduler charges reached 207.8933 H100-hours. The common volume now uses a preallocated file for each worker. Four concurrent synthetic transfers of 192 MiB each passed full destination readback. A new matched release repeats the whole cohort with this transport change to keep its source identity consistent.
