# Questions for the supervisor

Details and counts are in `DECISIONS.md` (O-numbers). Remove a question once it is
answered and record the answer there.

## Raised by us

1. **Target timing (O-8).** We plan to define targets as glucose interpolated at
   meal time + 15, 30, ..., 120 min, requiring a real reading on each side of every
   target time, at most 20 min apart. The alternative is to use the next 8 readings
   after the meal, but then "+15" can be anywhere from +1 to +15 min. Is
   interpolating the targets acceptable?
2. **Local-time disagreements (O-5).** 478 of 91,482 food records have a non-zero
   `local_time_disagreement_minutes`, always whole hours (±60, 300-540 min), which
   looks like DST or time-zone shifts. Which time is the true eating time for these
   records? We keep them for now.

3. **Zero nutrients (O-4).** 4,905 food records have 0 kcal; 4,886 of them have 0
   carbs, fat and protein too, yet 4,858 have a positive eaten quantity in grams.
   The README says some zeros may be earlier filling. Is there a way to tell real
   zeros (e.g. water, black coffee) from unknown values? We keep them for now.

## Also open (from the README and the decision log)

4. **Timezone.** The README assumes naive `read_at` / `eaten_at` are UTC, converted
   to Europe/Zurich. Is that right?
5. **Meal grouping (O-2).** Records are never less than 30 min apart, so food seems
   already merged within ~30 min upstream. Is 30 min the intended window?
6. **Units.** Which units do the micronutrient and food-group columns use?
7. **`is_standardized_meal`.** What does this flag mean?
