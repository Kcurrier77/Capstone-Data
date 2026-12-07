library(readxl)
library(dplyr)

df <- read_excel("C:/Users/sandg/Documents/HOMEWORK/Capstone/Datasets/Master Dataset.xlsx")
internet_col <- "Number of internet users worldwide from 2005 to 2025 (in millions)"
broadband_col <- "% of US Households With Broadband Internet"
yt_users_col  <- "YouTube Users from 2006 to 2025 In Millions"
yt_revenue_col <- "YouTube Advertising Revenue in Millions"
yt_watch_col <- "YouTube Average Daily Watch Time in Minutes"
tt_users_col <- "TikTok Users from 2006 to 2025 in Millions"
tt_revenue_col <- "TikTok Advertising Revenue in Millions"
tt_watch_col <- "TikTok Average Daily Watch Time in Minutes"
tw_users_col <- "Twitch Users from 2006 to 2025 In Millions"
tw_revenue_col <- "Twitch Advertising Revenue in Millions"
cable_users_col <- "US Cable Households from 2006 to 2025 in Millions"
cable_revenue_col <- "US Cable Advertising Revenue in Millions"
cable_watch_col <- "US Cable Average Daily Watch Time in Minutes"

model_yt_users <- lm(get(yt_users_col) ~ get(internet_col), data = df)
model_cable_users <- lm(get(cable_users_col) ~ get(broadband_col), data = df)
model_tt_users<- lm(get(tt_users_col) ~ get(internet_col), data = df)
model_tw_users <- lm(get(tw_users_col) ~ get(internet_col), data = df)
model_yt_revenue <- lm(get(yt_revenue_col) ~ get(internet_col), data = df)
model_cable_revenue <- lm(get(cable_revenue_col) ~ get(broadband_col), data = df)
model_tt_revenue<- lm(get(tt_revenue_col) ~ get(internet_col), data = df)
model_tw_revenue <- lm(get(tw_revenue_col) ~ get(internet_col), data = df)
model_yt_watch <- lm(get(yt_watch_col) ~ get(internet_col), data = df)
model_cable_watch <- lm(get(cable_watch_col) ~ get(broadband_col), data = df)
model_tt_watch <- lm(get(tt_watch_col) ~ get(internet_col), data = df)
model_global_cable_users <- lm(get(cable_users_col) ~ get(internet_col), data = df)
model_global_cable_revenue <- lm(get(cable_revenue_col) ~ get(internet_col), data = df)
model_global_cable_watch <- lm(get(cable_watch_col) ~ get(internet_col), data = df)

run_cor_test <- function(col_x, col_y, paired = FALSE) {

  sub_df <- df %>% select(Year, all_of(col_x), all_of(col_y)) %>% na.omit()
  x <- sub_df[[col_x]]
  y <- sub_df[[col_y]]
  cor.test(x,y)
}

run_t_test <- function(col_x, col_y, paired = FALSE) {
  
  sub_df <- df %>% select(Year, all_of(col_x), all_of(col_y)) %>% na.omit()
  x <- sub_df[[col_x]]
  y <- sub_df[[col_y]]
  t.test(x,y)
}

run_cor_test(tt_watch_col,cable_watch_col)
run_t_test(yt_users_col,cable_users_col)

summary(model_yt_users)
summary(model_yt_revenue)
summary(model_yt_watch)
summary(model_tt_users)
summary(model_tt_revenue)
summary(model_tt_watch)
summary(model_tw_users)
summary(model_tw_revenue)
summary(model_cable_users)
summary(model_cable_revenue)
summary(model_cable_watch)
summary(model_global_cable_users)
summary(model_global_cable_revenue)
summary(model_global_cable_watch)

annual_cor_pvalues <- function(col_x, col_y) {
  sub_df <- df %>% select(Year, all_of(col_x), all_of(col_y)) %>% na.omit()
  stats_matrix <- sapply(3:nrow(sub_df), function(i) {
    res <- cor.test(sub_df[[col_x]][1:i], sub_df[[col_y]][1:i])
    c(Year = sub_df$Year[i], n = i, r = unname(res$estimate), p_value = res$p.value)
  })
  as.data.frame(t(stats_matrix))
}

annual_cor_pvalues(cable_users_col, youtube_users_col)


annual_regression_stats <- function(col_x, col_y) {
  sub_df <- df %>%
    select(Year, all_of(col_x), all_of(col_y)) %>%
    na.omit()
  stats_matrix <- sapply(3:nrow(sub_df), function(i) {
    x_sub <- sub_df[[col_x]][1:i]
    y_sub <- sub_df[[col_y]][1:i]
    cor_res <- cor.test(x_sub, y_sub)
    fit <- lm(y_sub ~ x_sub)
    s <- summary(fit)
    resids <- residuals(fit)
    c(Year= sub_df$Year[i],n= i,r= unname(cor_res$estimate),p_value= cor_res$p.value,r_squared = s$r.squared,adj_r_squared = s$adj.r.squared,
      rmse  = sqrt(mean(resids^2)),mae = mean(abs(resids))
    )
  })
  as.data.frame(t(stats_matrix))
}

annual_regression_stats(broadband_col, cable_watch_col)

platform_order <- c("YouTube", "TikTok", "Twitch", "US Cable")
df_mentor <- read_excel("C:/Users/sandg/Documents/HOMEWORK/Capstone/Datasets/Mentor Dataset.xlsx") %>%
  rename(Year = 1) %>%
  rename_with(trimws) %>%
  mutate(Platform = factor(Platform, levels = platform_order)) %>%
  distinct(Platform, Year, .keep_all = TRUE) %>%
  arrange(Platform, Year) %>%
  group_by(Platform) %>%
  mutate(
    users_diff    = `Platform Users` - lag(`Platform Users`),
    users_yoy_pct = (users_diff / lag(`Platform Users`)) * 100,
    rev_diff      = `Platform Revenue` - lag(`Platform Revenue`),
    rev_yoy_pct   = (rev_diff / lag(`Platform Revenue`)) * 100
  ) %>%
  ungroup()

write.csv(
  df_mentor,
  "C:/Users/sandg/Documents/HOMEWORK/Capstone/Datasets/df_mentor_full.csv",
  row.names = FALSE
)