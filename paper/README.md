# Paper results

Each folder keeps a table or figure script beside the stored values it reads. See the root [reproduction table](../README.md#reproduce-the-paper) for commands and current status.

| Folder | Result |
|---|---|
| `table1_training_cost/` | training time |
| `table2_training_data/` | selected training examples by source |
| `table3_pointing_accuracy/` | pointing accuracy from stored answers |
| `table4_speed/` | output tokens and request time |
| `table5_general_skills/` | general skills before and after training |
| `figure1_four_answers/` | four answers to the same pointing request |
| `figure2_examples_seen/` | accuracy against examples seen |
| `supplement/` | Table S7 answer length |

`stored_answers/` holds the answer pack shared by the scoring scripts. `fonts/` holds the figure fonts.

The Figure 1 folder holds the stored answers and token counts; drawing the submitted figure needs the photograph, which is not included. The Figure 2 builder draws the submitted plot and its companion script prints Table S9. Table 4 and Table 5 builders print the submitted tables. The four specialist Detect cells and two JSON Tool-calls readings in Table 5 are copied from the submitted tables because their per-answer sources are not included. The precision and recall table for Table 3 sits in `table3_pointing_accuracy/`.
