"""Build a fixed synthetic diagnostic panel."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data_groups import normalized

# Edit counts describe construction, not human-rated severity.
SENTENCES = [
    ("transport", ["verb_form", "main_clause_word_order"],
     "Trots den hårda vinden lyckades färjepersonalen säkra lasten innan båten lämnade kajen.",
     "Trots den hårda vinden lyckades färjepersonalen säkrar lasten innan båten lämnade kajen.",
     "Trots den hårda vinden färjepersonalen lyckades säkrar lasten innan båten lämnade kajen."),
    ("museum", ["adjective_agreement", "modal_infinitive"],
     "Museets nya audioguide finns på flera språk, så även utländska besökare kan följa visningen.",
     "Museets ny audioguide finns på flera språk, så även utländska besökare kan följa visningen.",
     "Museets ny audioguide finns på flera språk, så även utländska besökare kan följer visningen."),
    ("laboratory", ["supine_after_auxiliary", "main_clause_word_order"],
     "När jordproverna hade torkat vägde forskaren dem på samma våg som dagen innan.",
     "När jordproverna hade torkade vägde forskaren dem på samma våg som dagen innan.",
     "När jordproverna hade torkade forskaren vägde dem på samma våg som dagen innan."),
    ("equipment_loan", ["local_pronoun_gender", "modal_infinitive"],
     "Den som vill låna ett mikroskop behöver boka det senast dagen före besöket.",
     "Den som vill låna ett mikroskop behöver boka den senast dagen före besöket.",
     "Den som vill lånar ett mikroskop behöver boka den senast dagen före besöket."),
    ("association_notice", ["adjective_number", "supine_after_auxiliary"],
     "Vår förening har köpt två begagnade symaskiner som medlemmarna får använda utan kostnad.",
     "Vår förening har köpt två begagnad symaskiner som medlemmarna får använda utan kostnad.",
     "Vår förening har köpa två begagnad symaskiner som medlemmarna får använda utan kostnad."),
    ("gardening_instruction", ["modal_infinitive", "main_clause_word_order"],
     "Om termometern visar minusgrader bör du stänga ventilen innan du lämnar växthuset.",
     "Om termometern visar minusgrader bör du stänger ventilen innan du lämnar växthuset.",
     "Om termometern visar minusgrader du bör stänger ventilen innan du lämnar växthuset."),
    ("visitor_information", ["infinitive_after_att", "determiner_gender"],
     "Det nya observationsdäcket gör det lättare för barnen att se över staketet.",
     "Det nya observationsdäcket gör det lättare för barnen att ser över staketet.",
     "Den nya observationsdäcket gör det lättare för barnen att ser över staketet."),
    ("customer_query", ["subordinate_negation_order", "predicative_agreement"],
     "Jag undrar varför leveransen inte kom fram trots att adressen var korrekt.",
     "Jag undrar varför leveransen kom inte fram trots att adressen var korrekt.",
     "Jag undrar varför leveransen kom inte fram trots att adressen var korrekta."),
    ("rehearsal", ["noun_number", "finite_verb_form"],
     "Båda deltagarna lämnade sina namn på listan innan repetitionen började.",
     "Båda deltagaren lämnade sina namn på listan innan repetitionen började.",
     "Båda deltagaren lämnade sina namn på listan innan repetitionen börja."),
    ("craft_instruction", ["modal_infinitive", "infinitive_after_att"],
     "För att få en jämn yta måste leran knådas ordentligt innan den formas till en skål.",
     "För att få en jämn yta måste leran knådades ordentligt innan den formas till en skål.",
     "För att får en jämn yta måste leran knådades ordentligt innan den formas till en skål."),
    ("concert_report", ["main_clause_word_order", "infinitive_after_att"],
     "Efter föreställningen tackade dirigenten publiken och bad musikerna att komma fram till scenkanten.",
     "Efter föreställningen dirigenten tackade publiken och bad musikerna att komma fram till scenkanten.",
     "Efter föreställningen dirigenten tackade publiken och bad musikerna att kommer fram till scenkanten."),
    ("outdoor_trip", ["missing_preposition", "adjective_number"],
     "Vi valde ett tält med förstärkta sömmar eftersom prognosen varnade för kraftigt regn.",
     "Vi valde ett tält med förstärkta sömmar eftersom prognosen varnade kraftigt regn.",
     "Vi valde ett tält med förstärkt sömmar eftersom prognosen varnade kraftigt regn."),
    ("equipment_planning", ["modal_infinitive", "determiner_gender"],
     "Ingen av deltagarna visste hur länge batteriet skulle räcka i den kalla luften.",
     "Ingen av deltagarna visste hur länge batteriet skulle räcker i den kalla luften.",
     "Ingen av deltagarna visste hur länge batteriet skulle räcker i det kalla luften."),
    ("retail_information", ["definite_noun_form", "passive_verb_form"],
     "Den lilla bokhandeln erbjuder gratis inslagning av böcker som köps före jul.",
     "Den lilla bokhandel erbjuder gratis inslagning av böcker som köps före jul.",
     "Den lilla bokhandel erbjuder gratis inslagning av böcker som köpa före jul."),
    ("veterinary_visit", ["determiner_gender", "finite_verb_form"],
     "Hunden väntade lugnt medan veterinären undersökte den skadade tassen.",
     "Hunden väntade lugnt medan veterinären undersökte det skadade tassen.",
     "Hunden väntade lugnt medan veterinären undersöka det skadade tassen."),
    ("personal_purchase", ["supine_after_auxiliary", "modal_infinitive"],
     "Jag har sparat kvittot för att kunna byta hjälmen om storleken inte passar.",
     "Jag har sparade kvittot för att kunna byta hjälmen om storleken inte passar.",
     "Jag har sparade kvittot för att kunna byter hjälmen om storleken inte passar."),
    ("food_handling", ["definite_noun_form", "modal_infinitive"],
     "De färska bären måste kylas snabbt för att behålla sin smak under transporten.",
     "De färska bär måste kylas snabbt för att behålla sin smak under transporten.",
     "De färska bär måste kyldes snabbt för att behålla sin smak under transporten."),
    ("workplace_information", ["modal_infinitive", "main_clause_word_order"],
     "På anslagstavlan står det vem man ska kontakta om nyckelkortet slutar fungera.",
     "På anslagstavlan står det vem man ska kontaktar om nyckelkortet slutar fungera.",
     "På anslagstavlan det står vem man ska kontaktar om nyckelkortet slutar fungera."),
    ("course_instruction", ["adjective_gender", "finite_verb_form"],
     "Det är viktigt att varje deltagare får en egen kopia av instruktionerna.",
     "Det är viktigt att varje deltagare får en eget kopia av instruktionerna.",
     "Det är viktigt att varje deltagare få en eget kopia av instruktionerna."),
    ("travel_account", ["main_clause_word_order", "verb_form"],
     "Eftersom tåget var försenat hann vi läsa igenom hela artikeln innan vi kom fram.",
     "Eftersom tåget var försenat vi hann läsa igenom hela artikeln innan vi kom fram.",
     "Eftersom tåget var försenat vi hann läste igenom hela artikeln innan vi kom fram."),
    ("nature_information", ["missing_preposition", "finite_verb_form"],
     "Guiden tog reda på vilka fiskarter som klarar sig när sjön fryser.",
     "Guiden tog reda vilka fiskarter som klarar sig när sjön fryser.",
     "Guiden tog reda vilka fiskarter som klarar sig när sjön frysa."),
    ("student_notice", ["modal_infinitive", "verb_form"],
     "Studenterna fick veta att laboratoriet skulle vara stängt medan ventilationssystemet reparerades.",
     "Studenterna fick veta att laboratoriet skulle är stängt medan ventilationssystemet reparerades.",
     "Studenterna fick vet att laboratoriet skulle är stängt medan ventilationssystemet reparerades."),
    ("sports_report", ["noun_number", "main_clause_word_order"],
     "Före tävlingen kontrollerade domaren att båda lagens utrustning uppfyllde kraven.",
     "Före tävlingen kontrollerade domaren att båda lagets utrustning uppfyllde kraven.",
     "Före tävlingen domaren kontrollerade att båda lagets utrustning uppfyllde kraven."),
    ("staff_planning", ["adjective_gender", "infinitive_after_att"],
     "Ett tydligt schema hjälper personalen att fördela arbetet när flera grupper anländer samtidigt.",
     "Ett tydlig schema hjälper personalen att fördela arbetet när flera grupper anländer samtidigt.",
     "Ett tydlig schema hjälper personalen att fördelar arbetet när flera grupper anländer samtidigt."),
]

# Genre, contrast type, short/long variants and optional context.
PARAGRAPHS = [
    ("local_business", "main_clause_word_order",
     "Vid gryningen öppnade kiosken.", "Vid gryningen kiosken öppnade.",
     "Senare på förmiddagen levererade grossisten ett nytt parti drycker till lagret bakom den lilla serveringen vid busstorget.",
     "Senare på förmiddagen grossisten levererade ett nytt parti drycker till lagret bakom den lilla serveringen vid busstorget.", "", None),
    ("museum_access", "modal_infinitive",
     "Besökarna får fotografera skulpturen.", "Besökarna får fotograferar skulpturen.",
     "Barnfamiljerna får använda den breda rampen vid entrén och kan lämna sina barnvagnar i den bevakade garderoben innan de går upp till utställningen.",
     "Barnfamiljerna får använder den breda rampen vid entrén och kan lämna sina barnvagnar i den bevakade garderoben innan de går upp till utställningen.", "",
     "Barnfamiljerna får använder den breda rampen vid entrén och kan lämnar sina barnvagnar i den bevakade garderoben innan de går upp till utställningen."),
    ("inventory", "adjective_gender",
     "På bordet låg ett trasigt ur.", "På bordet låg ett trasig ur.",
     "Under inventeringen hittade vaktmästaren dessutom ett trasigt mikroskop som hade stått oanvänt i biologisalen sedan vårterminens slut.",
     "Under inventeringen hittade vaktmästaren dessutom ett trasig mikroskop som hade stått oanvänt i biologisalen sedan vårterminens slut.", "", None),
    ("municipal_service", "supine_after_auxiliary",
     "Sopbilen har hämtat avfallet.", "Sopbilen har hämtade avfallet.",
     "Kommunen har beställt nya sorteringskärl och har planerat fler hämtningar under sommaren för att undvika överfulla behållare vid badplatsen.",
     "Kommunen har beställde nya sorteringskärl och har planerat fler hämtningar under sommaren för att undvika överfulla behållare vid badplatsen.", "",
     "Kommunen har beställde nya sorteringskärl och har planerade fler hämtningar under sommaren för att undvika överfulla behållare vid badplatsen."),
    ("event_contingency", "subordinate_negation_order",
     "Om hon inte svarar väntar vi.", "Om hon svarar inte väntar vi.",
     "Om teknikern inte hinner kontrollera anläggningen före helgen måste vi flytta invigningen till måndagen veckan därpå.",
     "Om teknikern hinner inte kontrollera anläggningen före helgen måste vi flytta invigningen till måndagen veckan därpå.", "", None),
    ("house_clearance", "adjective_number",
     "Vi hittade två slitna kartor.", "Vi hittade två sliten kartor.",
     "På övervåningen låg två slitna resväskor bredvid tre rostiga verktyg som den tidigare ägaren hade lämnat kvar efter renoveringen av huset.",
     "På övervåningen låg två sliten resväskor bredvid tre rostiga verktyg som den tidigare ägaren hade lämnat kvar efter renoveringen av huset.", "",
     "På övervåningen låg två sliten resväskor bredvid tre rostig verktyg som den tidigare ägaren hade lämnat kvar efter renoveringen av huset."),
    ("reception_furnishing", "local_pronoun_gender",
     "Vi köpte ett akvarium och fyllde det.", "Vi köpte ett akvarium och fyllde den.",
     "Till receptionen beställde vi ett vitrinskåp och ställde det intill fönstret så att gästerna kunde se föremålen från korridoren.",
     "Till receptionen beställde vi ett vitrinskåp och ställde den intill fönstret så att gästerna kunde se föremålen från korridoren.", "", None),
    ("meeting_administration", "missing_preposition",
     "Mira tog hand om bokningen.", "Mira tog hand bokningen.",
     "Efter föräldramötet tog Jonas hand om protokollet och såg till att alla vårdnadshavare fick en kopia innan veckan var slut.",
     "Efter föräldramötet tog Jonas hand protokollet och såg till att alla vårdnadshavare fick en kopia innan veckan var slut.", "", None),
    ("transport_news", "determiner_gender",
     "Det lilla tåget stannade.", "Den lilla tåget stannade.",
     "Det lilla flygplanet landade försiktigt på gräsfältet bakom verkstaden medan mekanikern väntade med reservdelarna vid den öppna hangaren.",
     "Den lilla flygplanet landade försiktigt på gräsfältet bakom verkstaden medan mekanikern väntade med reservdelarna vid den öppna hangaren.", "", None),
    ("workshop_diary", "infinitive_after_att",
     "Hon började att sortera fröna.", "Hon började att sorterar fröna.",
     "Under eftermiddagen började arbetslaget att sortera de sista brädorna efter längd så att snickaren kunde välja material till räcket.",
     "Under eftermiddagen började arbetslaget att sorterar de sista brädorna efter längd så att snickaren kunde välja material till räcket.", "", None),
    ("course_arrival", "missing_finite_verb",
     "Alla gäster är redan här.", "Alla gäster redan här.",
     "Samtliga deltagare från grannkommunen är redan på plats i samlingssalen där kursledaren delar ut mappar och visar dagens program.",
     "Samtliga deltagare från grannkommunen redan på plats i samlingssalen där kursledaren delar ut mappar och visar dagens program.", "", None),
    ("railway_preservation", "cross_sentence_pronoun_gender",
     "Det skulle renoveras.", "Den skulle renoveras.",
     "Efter sommaren skulle det köras till museet i grannstaden, där en grupp frivilliga redan hade förberett en plats i den stora hallen.",
     "Efter sommaren skulle den köras till museet i grannstaden, där en grupp frivilliga redan hade förberett en plats i den stora hallen.",
     "På stationen stod ett rostigt lok.", None),
    ("public_infrastructure", "cross_sentence_pronoun_gender",
     "Den gick att använda.", "Det gick att använda.",
     "Enligt tidplanen skulle den öppnas för allmänheten på fredagen så att cyklisterna äntligen kunde ta den korta vägen över ån.",
     "Enligt tidplanen skulle det öppnas för allmänheten på fredagen så att cyklisterna äntligen kunde ta den korta vägen över ån.",
     "Kommunen invigde en nybyggd gångbro.", None),
    ("sailing_club", "cross_sentence_pronoun_gender",
     "Det vägde nästan ingenting.", "Den vägde nästan ingenting.",
     "Enligt tillverkaren skulle det tåla de kraftiga vindarna på öppet vatten utan att förlora formen under längre tävlingar.",
     "Enligt tillverkaren skulle den tåla de kraftiga vindarna på öppet vatten utan att förlora formen under längre tävlingar.",
     "Klubben fick ett nytt segel.", None),
    ("craft_shop", "cross_sentence_pronoun_gender",
     "Den kostade mycket.", "Det kostade mycket.",
     "Bakom disken stod den på en upplyst hylla tillsammans med andra föremål som hade tillverkats av lokala konsthantverkare under sommaren.",
     "Bakom disken stod det på en upplyst hylla tillsammans med andra föremål som hade tillverkats av lokala konsthantverkare under sommaren.",
     "Butiken visade en rund glasvas.", None),
    ("building_maintenance", "adjective_number",
     "De nya låsen fungerar.", "De nytt låsen fungerar.",
     "De nya ledningarna ligger skyddade under golvet och ska besiktigas av en behörig elektriker innan personalen får använda köket igen.",
     "De nytt ledningarna ligger skyddade under golvet och ska besiktigas av en behörig elektriker innan personalen får använda köket igen.", "", None),
    ("venue_closing", "modal_infinitive",
     "Vakten kunde låsa grinden.", "Vakten kunde låste grinden.",
     "Personalen kunde stänga av värmen i den tomma paviljongen efter att alla deltagare hade hämtat sina saker och lämnat området.",
     "Personalen kunde stängde av värmen i den tomma paviljongen efter att alla deltagare hade hämtat sina saker och lämnat området.", "", None),
    ("conference_transport", "main_clause_word_order",
     "Därför väntade vi utanför.", "Därför vi väntade utanför.",
     "Därför beställde arrangören en extra buss som kunde hämta de sista deltagarna vid parkeringen och köra dem tillbaka till konferenshotellet.",
     "Därför arrangören beställde en extra buss som kunde hämta de sista deltagarna vid parkeringen och köra dem tillbaka till konferenshotellet.", "", None),
    ("school_project", "modal_infinitive",
     "Eleverna vill plantera örter.", "Eleverna vill planterar örter.",
     "Flera lärare vill anlägga en liten odlingsyta intill matsalen så att eleverna kan följa hur växterna förändras under vårterminen.",
     "Flera lärare vill anlägger en liten odlingsyta intill matsalen så att eleverna kan följa hur växterna förändras under vårterminen.", "", None),
    ("housing_notice", "missing_preposition",
     "Vi väntar på elektrikern.", "Vi väntar elektrikern.",
     "Under tiden väntar grannarna på besked från fastighetsägaren om när den trasiga porttelefonen ska bytas ut och hur arbetet påverkar tillträdet.",
     "Under tiden väntar grannarna besked från fastighetsägaren om när den trasiga porttelefonen ska bytas ut och hur arbetet påverkar tillträdet.", "", None),
    ("horticulture", "verb_form",
     "Växterna behöver vattnas.", "Växterna behöver vattnades.",
     "De känsligaste plantorna behöver täckas med fiberduk när temperaturen sjunker på kvällen, särskilt om himlen är klar och vinden har lagt sig.",
     "De känsligaste plantorna behöver täcktes med fiberduk när temperaturen sjunker på kvällen, särskilt om himlen är klar och vinden har lagt sig.", "", None),
    ("theatre_notice", "predicative_number",
     "Fönstren är stängda.", "Fönstren är stängd.",
     "De stora dörrarna mot innergården är stängda och de tjocka gardinerna är fördragna för att ljud och ljus från gatan inte ska störa publiken.",
     "De stora dörrarna mot innergården är stängd och de tjocka gardinerna är fördragna för att ljud och ljus från gatan inte ska störa publiken.", "",
     "De stora dörrarna mot innergården är stängd och de tjocka gardinerna är fördragen för att ljud och ljus från gatan inte ska störa publiken."),
    ("technical_project", "supine_after_auxiliary",
     "Teknikern hade hittat felet.", "Teknikern hade hittade felet.",
     "Projektgruppen hade förberett en detaljerad tidsplan för bytet av utrustning så att undervisningen kunde fortsätta utan längre avbrott under veckan.",
     "Projektgruppen hade förberedde en detaljerad tidsplan för bytet av utrustning så att undervisningen kunde fortsätta utan längre avbrott under veckan.", "", None),
    ("landscape_description", "adjective_gender",
     "Ett smalt spår syntes.", "Ett smal spår syntes.",
     "Ett smalt dike löpte längs kanten av betesmarken och ledde bort regnvattnet mot den gamla dammen nedanför den nybyggda ladan.",
     "Ett smal dike löpte längs kanten av betesmarken och ledde bort regnvattnet mot den gamla dammen nedanför den nybyggda ladan.", "", None),
]


def build_panel():
    rows = []
    for index, (genre, errors, clean, mild, severe) in enumerate(SENTENCES, 1):
        fid = f"fresh{index:03d}"
        rows.append({"family_id": fid, "kind": "sentence", "genre": genre,
            "variants": [{"variant_id": f"{fid}_{name}", "text": text,
                          "error_count": count, "expected_rank": rank, "variant_type": name,
                          "core": True}
                         for name, text, count, rank in (("clean", clean, 0, 2),
                             ("mild", mild, 1, 1), ("severe", severe, 2, 0))],
            "error_types": errors, "comments": "Clean, one-error and two-error variants have assigned ranks, not human ratings.",
            "authorship": "Synthetic diagnostic examples."})
    for index, (genre, error, short, short_bad, long, long_bad, prefix, concentrated) in enumerate(PARAGRAPHS, 25):
        fid = f"fresh{index:03d}"
        join = lambda s, l: " ".join(part for part in (prefix, s, l) if part)
        variants = [
            ("clean", join(short, long), 0, 2),
            ("error_short_sentence", join(short_bad, long), 1, 1),
            ("error_long_sentence", join(short, long_bad), 1, 1),
            ("errors_both", join(short_bad, long_bad), 2, 0),
        ]
        if concentrated:
            variants.append(("errors_concentrated", join(short, concentrated), 2, 0))
        context = error == "cross_sentence_pronoun_gender"
        comments = "One-error variants share an assigned rank; this is not a human-rated tie."
        if context:
            comments += " Pronoun references can be ambiguous; these context probes are scored separately."
        if concentrated:
            comments += " The concentration variant puts both errors in the long sentence; equal counts do not establish equal severity."
        rows.append({"family_id": fid, "kind": "paragraph", "genre": genre,
            "variants": [{"variant_id": f"{fid}_{name}", "text": text,
                          "error_count": count, "expected_rank": rank, "variant_type": name,
                          "core": name != "errors_concentrated"}
                         for name, text, count, rank in variants],
            "error_types": [error], "comments": comments, "cross_sentence": context,
            "short_sentence_word_count": len(short.split()), "long_sentence_word_count": len(long.split()),
            "authorship": "Synthetic diagnostic examples."})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    families = build_panel()
    variants = [variant for family in families for variant in family["variants"]]
    assert len(families) == 48 and len(variants) == 172
    assert sum(v["core"] for v in variants) == 168
    assert len({v["variant_id"] for v in variants}) == 172
    assert len({normalized(v["text"]) for v in variants}) == 172
    assert sum(f["kind"] == "sentence" for f in families) == 24
    assert sum(f["kind"] == "paragraph" for f in families) == 24
    assert all(f["long_sentence_word_count"] > f["short_sentence_word_count"] for f in families if f["kind"] == "paragraph")
    panel = args.output / "fresh_panel.jsonl"
    panel.write_text("".join(json.dumps(f, ensure_ascii=False, sort_keys=True) + "\n" for f in families), encoding="utf-8")
    print(f"Wrote {len(variants)} variants across {len(families)} families to {panel}")


if __name__ == "__main__":
    main()
