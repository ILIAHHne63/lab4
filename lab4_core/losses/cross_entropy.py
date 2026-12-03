"""Кросс-энтропия по эталонным операциям и аргументам."""

def cross_entropy_loss(model, context, references, masks):
    """Среднее -log p эталонного токена по всем решениям, включая STOP."""
    log_prob, token_counts = model.teacher_forcing(context, references, **masks)
    return -log_prob.sum() / token_counts.sum()
