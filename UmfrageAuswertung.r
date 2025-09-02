library(rstanarm)
options(mc.cores = parallel::detectCores())
library(daatools)
Library(R)
library(dplyr)

df_train = read.csv('UmfrageDaten/Masterarbeit_sample_100.csv', stringsAsFactors = TRUE)
df_Aufbereitung = df_train[,-1]

#Likert Umwandlung 1

likert_levels <- c(
  "Stimme überhaupt nicht zu",
  "Stimme nicht zu",
  "Stimme weder zu noch lehne ich ab",
  "Stimme zu",
  "Stimme voll zu"
)


df_Aufbereitunglikert <- df_Aufbereitung %>%
  mutate(across(
    5:75,
    ~ if (all(na.omit(.x) %in% likert_levels)) {
      as.numeric(factor(.x, levels = likert_levels, ordered = TRUE)) - 3
    } else {
      .x  # Spalte unverändert lassen
    }
  ))

likert_levels_bad_good <- c(
  "sehr gut",
  "gut",
  "mittel",
  "eher schlecht",
  "schlecht"
)


df_Aufbereitunglikert <- df_Aufbereitunglikert %>%
  mutate(across(
    5:75,
    ~ if (all(na.omit(.x) %in% likert_levels_bad_good)) {
      as.numeric(factor(.x, levels = likert_levels_bad_good, ordered = TRUE)) - 3
    } else {
      .x  # Spalte unverändert lassen
    }
  ))

filtered_HF = grep("^HF", names(df_Aufbereitung), value=TRUE, ignore.case=TRUE)

filtered_a_Group = grep("^x\\d+a", names(df_Aufbereitung), value = TRUE, ignore.case = TRUE)
filtered_b_Group = grep("^x\\d+b", names(df_Aufbereitung), value = TRUE, ignore.case = TRUE)


df_Group_a = df_Aufbereitunglikert[filtered_a_Group]
df_Group_b = df_Aufbereitunglikert[filtered_b_Group]
df_Hauptfrage = df_Aufbereitunglikert[filtered_HF]


hist(filtered_HF[1])

for(i in 1:3)
{
counts <- table(df_Hauptfrage[[i]])
barplot(counts,
        xlab = names(df)[i],
        ylab = "Häufigkeit",
        col = "steelblue")
}

questions_verstaendlichkeit <- c(
  "Die\\.Kriterien\\.machen\\.die\\.Intention\\.der\\.Story\\.klar\\.",
  "Die\\.Aussagen\\.sind\\.eindeutig\\.und\\.vermeiden\\.Mehrdeutigkeit\\.",
  "Wichtige\\.Begriffe\\.sind\\.verständlich\\.oder\\.aus\\.dem\\.Kontext\\.ableitbar\\."
)

questions_spezifizierbarkeit <- c(
  "Die\\.Kriterien\\.sind\\.so\\.präzise\\.dass\\.sie\\.als\\.Testfälle\\.implementierbar\\.sind\\.",
  "Jede\\.Bedingung\\.ist\\.überprüfbar\\.und\\.nachstellbar\\."
)

questions_technische_richtigkeit <- c(
  "Die\\.Kriterien\\.sind\\.mit\\.der\\.beschriebenen\\.Systemumgebung\\.vereinbar\\.",
  "Es\\.werden\\.keine\\.technisch\\.falschen\\.Annahmen\\.getroffen\\."
)

questions_gesamturteil <- c(
  "Gesamtqualität\\.der\\.Kriterien\\.Tests\\."
)

questions_entscheidung <- c(
  "Würden\\.Sie\\.diese\\.Kriterien\\.Tests\\.in\\.ein\\.Backlog\\.übernehmen\\."
)

get_Columns_forquestion = function(questions, df)
{
  filtered <- grep(
    paste(questions, collapse = "|"),  # Kombiniert die Muster mit ODER
    names(df),
    value = TRUE,
    ignore.case = TRUE
  )

  
  return(df[, filtered])
  
}


df_Group_a_readability = get_Columns_forquestion(questions_readability, df_Group_a)
df_Group_a_understandability= get_Columns_forquestion(questions_verstaendlichkeit, df_Group_a)
df_Group_a_specification= get_Columns_forquestion(questions_spezifizierbarkeit, df_Group_a)
df_Group_a_technical_accurancy= get_Columns_forquestion(questions_technische_richtigkeit, df_Group_a)
df_Group_a_would_use = get_Columns_forquestion(questions_entscheidung, df_Group_a)
df_Group_a_complete_view=get_Columns_forquestion(questions_gesamturteil, df_Group_a)

df_Group_b_readability = get_Columns_forquestion(questions_readability, df_Group_b)
df_Group_b_understandability= get_Columns_forquestion(questions_verstaendlichkeit, df_Group_b)
df_Group_b_specification= get_Columns_forquestion(questions_spezifizierbarkeit, df_Group_b)
df_Group_b_technical_bccurancy= get_Columns_forquestion(questions_technische_richtigkeit, df_Group_b)
df_Group_b_would_use = get_Columns_forquestion(questions_entscheidung, df_Group_b)
df_Group_b_complete_view=get_Columns_forquestion(questions_gesamturteil, df_Group_b)




view(df_train)
