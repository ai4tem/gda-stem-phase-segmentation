# Strain data

| CSV | Contents |
| --- | --- |
| [coordinates.csv](coordinates.csv) | Atomic-column positions in image pixels (`y,x`). The full field has 623 positions. The local meshes use 84 positions in Region I (`mixed_phase`) and 82 in Region II (`o3_interior`). |
| [localization_screening.csv](localization_screening.csv) | Full-field screening counts. Of 654 initial detections, 31 were manually excluded and 623 retained. The resulting mesh has 557 cells. |
| [reference_lattice.csv](reference_lattice.csv) | O1 and O3 reference geometries calculated from the full field, including the layer-parallel length, layer separation and reference angle used to calculate strain. |
| [reference_cells.csv](reference_cells.csv) | Cell ID, phase, centroid and three signed strains for each mesh cell. The full field contains 557 cells, Region I has 66 and Region II has 62. |
| [reference_profiles.csv](reference_profiles.csv) | The two strain profiles. Each contains 11 ordered cells with distance along the path, any gap before the cell, and its three strain values. |
| [reference_o3_comparison.csv](reference_o3_comparison.csv) | Percentage summaries for the three O3 strain components in Regions I and II, based on 31 and 62 O3 cells, respectively. |

In the cell and profile tables, `angular_index` is the relative angular change (shear strain), `normal_parallel` is layer-parallel normal strain and `normal_perpendicular` is layer-normal normal strain. Multiply these fractional values by 100 for percent. The [full-field images and screened positions](../stem/figure4/) share the Figure 4 image grid.
