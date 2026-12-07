ggplot(model_comparison,
       aes(x = Metric, y = Score, fill = Model)) +
  geom_col(position = "dodge") +
  labs(
    title = "Classification Model Performance Comparison",
    x = "Performance Metric",
    y = "Score (%)",
    fill = "Classification Model"
  ) +
  theme_minimal(base_size = 16) +
  theme(
    plot.title = element_text(
      size = 20,
      hjust = 0.5,
      face = "bold"
    ),
    axis.title.x = element_text(size = 16),
    axis.title.y = element_text(size = 16),
    axis.text.x = element_text(
      size = 14,
      angle = 20,
      hjust = 1
    ),
    axis.text.y = element_text(size = 14),
    legend.title = element_text(size = 15),
    legend.text = element_text(size = 13)
  )