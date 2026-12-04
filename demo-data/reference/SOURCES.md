# Source provenance

Reference extraction date: 2026-12-04. All historical reference values are aggregate public figures. Synthetic observations are generated independently of named incidents.

| ID | Source and locator | Extracted values and role |
|---|---|---|
| BSI2026_F4_7 | [BSI, Die Lage der IT-Sicherheit in Deutschland 2026, Figure 4-7, printed p. 90](https://bsi-lagebericht.de/system/files/download/2026-11/Die%20Lage%20der%20IT-Sicherheit%20in%20Deutschland%202026_komplett_201126_0.pdf#page=90) | Twelve quarterly counts of presumed leak-listed organizations attributed to Germany from 2023 Q3 to 2026 Q2. Fixed national aggregate reference for canonical simulation. |
| BSI2026_LEAK | [BSI, Leak Victims chapter](https://bsi-lagebericht.de/en/node/49) | Current reporting period total of 332 German presumed leak victims. This corroborates the sum of the four latest quarterly values in Figure 4-7. |
| BSI2026_F3_15 | [BSI, Cybercrime chapter, citing BKA Bundeslagebild Cybercrime](https://bsi-lagebericht.de/en/node/39) | 950 police-reported ransomware cases in 2024 and 1,041 in 2025. Separate comparison series only. |
| DESTATIS_POP2025 | [Destatis, Population by nationality and federal states](https://www.destatis.de/EN/Themes/Society-Environment/Population/Current-Population/Tables/population-by-laender-basis-2022.html) | Total populations of all 16 Länder, as of 2025-12-31. The 16 values sum to the published total of 83,467,117. Input date and values are stored in `regions.csv`. |
| DESTATIS_URS2024 | [Destatis, Business Register: legal units, employees and turnover 2024](https://www.destatis.de/EN/Themes/Economic-Sectors-Enterprises/Enterprises/Business-Register/Tables/business-register.html) | Legal-unit counts by WZ 2008 economic activity section. Values sum to the published total of 3,543,865. The source covers B–N and P–S. Used to construct approximate national sector proxies. |
| DESTATIS_REGIONAL | [Destatis GENESIS table 52111-0005](https://genesis.destatis.de/datenbank/online/statistic/52111%2A/table/52111-0005) | Relevant regional business-register table was identified. A directly verifiable full numeric regional extract was unavailable in the research interface, so population is used as a broad geographic size proxy. |
| STIX21 | [OASIS STIX 2.1, §10.11 Industry Sector Vocabulary](https://docs.oasis-open.org/cti/stix/v2.1/os/stix-v2.1-os.html) | Industry vocabulary for sector labels. WZ sections are mapped approximately many-to-one to 14 covered labels. |

## Scope and cross-checks

- The BSI 2026 Figure 4-7 quarterly values were transcribed from the report's chart table. The latest four quarters total 332, matching the BSI chapter's text. The 12 quarters total 742. The underlying data series was not independently reconstructed from individual events.
- BKA police case volumes corroborate broad changes in reported ransomware activity at national level but measure a different reporting population. They are unsuitable as additions to leak-site counts.
- The 2025 population table and 2024 national business register are fixed descriptive proxies. Their reference periods differ from the historical incident observation window. Their use is explicitly retrospective and appropriate for synthetic development fixtures rather than a historical as-of forecasting claim.
- Sector mappings are approximate. For example, WZ G includes wholesale, retail and motor-vehicle repairs, represented here as `retail`. WZ J includes information and communication, represented as `technology`. WZ K includes insurance, grouped under `financial-services`. WZ L/M/N/S are aggregated under `commercial`. The business-register table excludes agriculture and public administration sections, so this release has 14 represented sectors. The absence of other vocabulary entries is a coverage limitation.
- Country and federal-state codes are standard German ISO 3166-2 subdivisions. Entity identifiers, dates and cell-level incidence are all generated. The economic proxies support synthetic statistical variation and do not estimate observed victim distributions.
