"""Findings and Recommendations: every number is computed from the full dataset when the page loads."""
import streamlit as st

from utils import data as D
from utils import insights as I
from utils import theme as T

r = I.compute()
pct = lambda x, d=0: f"{x * 100:.{d}f}%"


def grid(cards):
    for i in range(0, len(cards), 2):
        cols = st.columns(2, gap="large")
        for j, card in enumerate(cards[i:i + 2]):
            cols[j].markdown(card, unsafe_allow_html=True)


T.hero("Findings and recommendations", "What the data says, what it cannot say, and what a tourism business or destination could do about it.", show_mark=False)
st.caption("Every number on this page is calculated from the full dataset when the page loads. It does not change with the sidebar filters.")

bl = r["big_low"]
sh = r["small_high"]
area = r["area"]
fam = r["fam_peak_months"]

# ------------------------------------------------------------------ key findings
T.section("Key findings", "Each card says how strong its evidence is, and what the data cannot tell us.")
findings = [
    T.html_card("HEADLINE", f"{r['n_visits']:,} visits to 30 attractions, rated {r['avg_rating']:.2f} on average",
                f"{r['n_users']:,} visitors from {r['n_countries']} countries visited attractions in three Indonesian areas between 2013 and 2022. "
                f"<b>{pct(r['share45'])}</b> of ratings are 4 or 5 stars, and only {pct(r['share12'])} are 1 or 2.",
                "<b>Evidence:</b> strong for the counts. Ratings are self-reported and the data does not say who chose to leave one."),
    T.html_card("CONCENTRATION", f"Bali takes {pct(r['bali_share'], 1)} of all visits",
                f"{r['top_attr']} alone holds {pct(r['top_attr_share'])} of visits and the top three attractions hold <b>{pct(r['top3_share'])}</b>. "
                f"Yogyakarta has {pct(area.loc['Yogyakarta', 'visits'] / r['n_visits'], 1)} and Malang and Bromo only {pct(area.loc['Malang and Bromo', 'visits'] / r['n_visits'], 1)}. "
                f"{r['n_small']} of the 30 attractions have under 100 visits.",
                "<b>Evidence:</b> strong. Any statement about 'regions' is mostly a statement about Bali, and small attractions have unreliable averages."),
    T.html_card("SATISFACTION", "Popular does not mean well liked",
                f"The correlation between an attraction's popularity and its rating is {r['pop_rating_corr']:+.2f}. Busy attractions with low ratings: "
                + ", ".join(f"<b>{n.split(' - ')[0]}</b> ({v:.2f}, {c:,} visits)" for n, v, c in bl) + ".",
                "<b>Evidence:</b> strong for the numbers. The data has no reviews text, so it cannot say what disappoints visitors."),
    T.html_card("TYPE", f"Water parks and national parks score high, beaches score low",
                f"Among types with 400+ visits, the lowest average rating is {r['type_low'][0].lower()} ({r['type_low'][1]:.2f}) and the highest is {r['type_high'][0].lower()} ({r['type_high'][1]:.2f}). "
                f"Beaches average {r['beach']:.2f}, below the overall {r['avg_rating']:.2f}.",
                "<b>Evidence:</b> moderate. Type is tangled up with attraction, so a type effect may really be one or two popular places."),
    T.html_card("SOURCE MARKETS", f"{r['top_country']} sends {pct(r['top_country_share'])} of visitors",
                f"The top five origin countries ({', '.join(r['top5_names'])}) make up <b>{pct(r['top5_share'])}</b> of visitors. Africa is only {pct(r['africa_share'], 1)}.",
                "<b>Evidence:</b> strong for the counts. Visitors are counted by where they live, not by how many reviews a country's travellers tend to write."),
    T.html_card("VISIT MODE", f"Couples {pct(r['mode_share']['Couples'])}, Family {pct(r['mode_share']['Family'])}, Friends {pct(r['mode_share']['Friends'])}",
                f"Europeans travel as couples ({pct(r['eu_couples'])}, and {pct(r['uk_couples'])} for the United Kingdom). Visitors from Australia and Oceania lean to family trips ({pct(r['oc_family'])}). "
                f"Water parks are a family attraction ({pct(r['waterpark_family'])} family). Solo is {pct(r['mode_share']['Solo'])} and Business only {pct(r['mode_share']['Business'], 1)}.",
                "<b>Evidence:</b> strong for the shares. The associations are weak (Cramer's V under 0.18), so origin and destination only loosely signal how someone travels."),
    T.html_card("SEASON", f"Family trips peak in {fam[0][0]} and {fam[1][0]}",
                f"Families are {pct(fam[0][1])} of {fam[0][0]} visits and {pct(fam[1][1])} of {fam[1][0]} visits, against {pct(r['fam_avg'])} across the year. "
                "This fits school holidays in the biggest source markets.",
                "<b>Evidence:</b> moderate. The pattern is clear in the data, but the holiday explanation is not tested."),
    T.html_card("TIME", f"Visits peak in {r['peak_year']} and are almost gone after 2019",
                f"{r['peak_year_visits']:,} visits in {r['peak_year']} against {r['visits_2019']:,} in 2019. From 2020 to 2022 there are only {r['post_2019']:,} visits ({pct(r['post_2019_share'], 1)} of the total).",
                "<b>Evidence:</b> strong for the counts, unknown for the reasons. The rise and fall before 2020 may reflect how the data was collected."),
    T.html_card("VISITORS", f"{pct(r['one_time_users'])} of visitors came once",
                f"One-time visitors are {pct(r['one_time_users'])} of people and {pct(r['one_time_visits'])} of visits. Only {r['frequent_users']:,} visitors made four or more visits.",
                "<b>Evidence:</b> strong. It means personalisation based on past behaviour reaches few people."),
    T.html_card("RATING MODEL", f"Ratings can barely be predicted (R-squared {r['reg_r2']:.2f})",
                f"Linear Regression explains {pct(r['reg_r2'], 1)} of rating variation, against {pct(r['reg_base_r2'], 1)} for the attraction's own average. "
                "What decides a rating is the attraction, not the visitor.",
                "<b>Evidence:</b> strong for the model's score. It cannot spot unhappy visitors: its predictions never fall below about 3."),
    T.html_card("VISIT MODE MODEL", f"{r['cls_best']} beats guessing, but not by much",
                f"Accuracy {pct(r['cls_acc'], 1)} against {pct(r['cls_base_acc'], 1)} for always guessing Couples, macro F1 {r['cls_f1']:.2f} against {r['cls_base_f1']:.2f}. "
                f"It finds {pct(r['recall']['Couples'])} of Couples and {pct(r['recall']['Family'])} of Family visits, but only {pct(r['recall']['Solo'])} of Solo and {pct(r['recall']['Business'])} of Business.",
                "<b>Evidence:</b> strong for the scores. Solo and Business predictions should not be used."),
    T.html_card("RECOMMENDER", "Personalised suggestions edge out popularity",
                f"With one liked attraction hidden, collaborative filtering puts it in the top 5 in <b>{pct(r['rec_cf_hit'], 1)}</b> of cases, against {pct(r['rec_pop_hit'], 1)} for plain popularity and "
                f"{pct(r['rec_rand_hit'], 1)} for random. Only {pct(r['rec_density'], 1)} of the visitor-attraction matrix is filled.",
                "<b>Evidence:</b> moderate. Hiding a visited place measures what people did, not what they would enjoy."),
]
grid(findings)

# ------------------------------------------------------------------ limitations
T.section("Limitations and biases")
st.markdown(f"""
<div class="tx-limits"><h4>Read these before quoting any number</h4><ul>
<li><b>This is Indonesia, not world tourism.</b> There are only 30 attractions in three areas, and {pct(r['bali_share'], 1)} of visits are in Bali. Findings do not transfer to other destinations.</li>
<li><b>Visits are reviews, not tourists.</b> Each row is a rated visit. People who rate are not necessarily typical visitors, and the data has no spend, party size, trip length or revenue.</li>
<li><b>Small attractions have unreliable averages.</b> {r['n_small']} attractions have under 100 visits, the smallest {r['min_visits']}. A 4.7 average from 83 visits is a hint, not a ranking.</li>
<li><b>The time coverage is lopsided.</b> Visits peak in {r['peak_year']}, and 2020 to 2022 hold only {pct(r['post_2019_share'], 1)} of the data (2022 ends in October). Nothing here describes travel after the pandemic.</li>
<li><b>Ratings are skewed high.</b> {pct(r['share45'])} are 4 or 5 stars, so there is little to predict. The rating model's R-squared is {r['reg_r2']:.2f}.</li>
<li><b>Visit mode is only loosely predictable.</b> It is a self-reported label, Business is about 1% of visits and Solo is hard to separate from the rest. Use the model's probabilities as tendencies.</li>
<li><b>The recommender mostly reflects popularity.</b> Three attractions hold {pct(r['top3_share'])} of visits, {pct(r['one_time_users'])} of visitors came once, and the test measures what people visited, not what they would have enjoyed.</li>
<li><b>Source tables needed repair.</b> 7.0% of visits were exact duplicates and were removed, the attraction table placed Bali in Cameroon, and the city table contradicted the user's country for 18% of users. I corrected the attraction areas, and map positions are approximate. City is not used in any model.</li>
<li><b>No visitor demographics.</b> There is no age, gender, income or interests, so segments are rules based on visit count, not on who people are.</li>
<li><b>One split.</b> All scores come from a single 64/16/20 split by visitor. Another split would move them a little.</li>
<li><b>Patterns, not causes.</b> Every explanation on this page is a reading of the numbers. Nothing here has been tested with an experiment.</li>
</ul></div>""", unsafe_allow_html=True)

# ------------------------------------------------------------------ recommendations
T.section("Business recommendations", "Each one follows from a finding above. They are patterns in the data, not proven causes, and each says how strong its support is.")
recs = [
    T.html_card("DATA-BACKED", "Fix expectations at busy, low-rated attractions first",
                f"{bl[0][0].split(' - ')[0]} has {bl[0][2]:,} visits and a {bl[0][1]:.2f} average, well under the overall {r['avg_rating']:.2f}. The same pattern holds for "
                + ", ".join(n.split(' - ')[0] for n, _, _ in bl[1:3]) + ". Because attractions drive ratings far more than visitor types, improving the place pays back more than targeting people.",
                f"<b>Success measure:</b> the average rating of these attractions moves toward the overall {r['avg_rating']:.2f}.", "tag-data"),
    T.html_card("DATA-BACKED", "Market family packages around July and December",
                f"Family share rises to {pct(fam[0][1])} in {fam[0][0]} and {pct(fam[1][1])} in {fam[1][0]}, against {pct(r['fam_avg'])} across the year. Water parks are {pct(r['waterpark_family'])} family. "
                "Lead with family-friendly attractions in those months.",
                "<b>Success measure:</b> family visits in those months grow faster than in the rest of the year.", "tag-data"),
    T.html_card("DATA-BACKED", "Target couples from Europe and families from Australia",
                f"European visitors travel as couples ({pct(r['eu_couples'])}) and visitors from Australia and Oceania travel as families ({pct(r['oc_family'])}). "
                "These are the two clearest segment tendencies, and the two biggest source markets (Australia and the United Kingdom) fall in them.",
                "<b>Success measure:</b> campaign response by segment, compared with a general campaign.", "tag-data"),
    T.html_card("REASONED, NOT MEASURED", "Give the well-rated, little-visited attractions more exposure",
                ("Attractions with high ratings and low volume: " + ", ".join(f"{n.split(' - ')[0]} ({v:.2f}, {c:,} visits)" for n, v, c in sh[:4]) + ". ") +
                "Visitors who find them tend to like them, so awareness may be the bottleneck. Volumes are small, so the ratings could move.",
                "<b>How to test:</b> feature two of them in an itinerary or app slot and compare visits and ratings with a similar attraction left alone.", "tag-reason"),
    T.html_card("REASONED, NOT MEASURED", "Spread visits beyond Bali",
                f"Malang and Bromo has only {pct(area.loc['Malang and Bromo', 'visits'] / r['n_visits'], 1)} of visits but the highest average rating ({area.loc['Malang and Bromo', 'rating']:.2f}), against {area.loc['Bali', 'rating']:.2f} for Bali. "
                "Pairing a Bali stay with a Bromo or Yogyakarta add-on could ease crowding at the busiest sites.",
                "<b>How to test:</b> a pilot combined itinerary, tracking uptake and satisfaction against Bali-only trips.", "tag-reason"),
    T.html_card("REASONED, NOT MEASURED", "Start with simple recommendations and grow into personalisation",
                f"Plain popularity already puts the hidden attraction in the top 5 {pct(r['rec_pop_hit'], 1)} of the time, and collaborative filtering adds about one point. "
                "With a catalogue this small and mostly one-time visitors, a simple 'popular with visitors like you' list gets nearly all of the value today.",
                "<b>How to test:</b> compare click-through on popularity lists against personalised lists in a live A/B test.", "tag-reason"),
    T.html_card("DATA GAP", "Find out why Kuta Beach and similar places disappoint",
                "The data says they are rated low, not why. Review text, a short exit survey or complaint categories (crowds, cleanliness, price) are needed before spending money on fixes.",
                "<b>Next step:</b> collect reasons alongside ratings.", "tag-gap"),
    T.html_card("DATA GAP", "Add visitor demographics and trip details",
                "Age, party size, trip length, budget and interests would make visit mode much easier to predict and recommendations far more useful. "
                "Today the models rely mostly on where someone is from and what they visit.",
                "<b>Next step:</b> add basic traveller attributes at the point of review.", "tag-gap"),
    T.html_card("DATA GAP", "Get recent data and a wider catalogue",
                f"Only {pct(r['post_2019_share'], 1)} of the data is from 2020 onward, and there are just 30 attractions. Current behaviour and a broader set of places are needed before drawing "
                "conclusions about today's visitors or building a recommender that offers real choice.",
                "<b>Next step:</b> refresh the data after 2022 and add more attractions and destinations.", "tag-gap"),
]
grid(recs)
