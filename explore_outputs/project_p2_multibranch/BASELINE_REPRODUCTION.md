# Foundation and Project P reproduction

The preserved Project P mask and native outcome tables reproduce its mean worst-reference errors of 0.000936 on Wikipedia and 0.009796 on Reddit. Serving Wikipedia query 134655 (seed 11) and Reddit query 577884 (original TGAT) returned exactly the stored feature lists and signed contributions. Seven verification worlds were included in each original 29-world explanation. [Live reproduction measurements](tables/reproduction.json)

P2 changes the task: three historical donors, 72 eligible coordinates, a new earlier-donor distribution and eight verified distinct held-out reference patterns. The original algorithm was rerun under these conditions using its original implementation. Its new common-panel worst errors, 0.007508 and 0.025418, are the appropriate paired comparators. The published Project P numbers serve solely as reproduction checks.

The first pilot recorded one factual forward, one complete historical backward and a four-step mask optimization on each of ten development contexts. A 40-world ceiling, one CPU thread per job, concurrent seed/target workers and shared immutable prefix banks left capacity for all 68 held-out query–predictor contexts. All three Wikipedia predictors and Reddit TGAT were kept frozen. [Pilot costs](tables/pilot_cost.csv) · [Frozen checkpoint records](locks/models.json)
