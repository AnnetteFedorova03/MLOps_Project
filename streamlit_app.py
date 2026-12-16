import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Анализ результатов инференса модели",
    layout="wide")


def generate_sample_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)

    room_types = ["Entire home/apt", "Private room", "Shared room", "Hotel room"]
    probs = [0.62, 0.34, 0.02, 0.02]

    n_base = 1200
    base_rooms = rng.choice(room_types, size=n_base, p=probs)
    base_prices = np.where(
        base_rooms == "Entire home/apt",
        rng.lognormal(mean=5.35, sigma=0.45, size=n_base),
        rng.lognormal(mean=4.45, sigma=0.40, size=n_base))
    baseline_table = pd.DataFrame(
        {
            "listing_id": np.arange(10000, 10000 + n_base),
            "room_type": base_rooms,
            "predicted_price": np.round(base_prices, 2)})

    n_new = 950
    new_rooms = rng.choice(room_types, size=n_new, p=probs)
    new_prices = np.where(
        new_rooms == "Entire home/apt",
        rng.lognormal(mean=5.42, sigma=0.48, size=n_new),
        rng.lognormal(mean=4.50, sigma=0.42, size=n_new))
    new_table = pd.DataFrame(
        {
            "listing_id": np.arange(20000, 20000 + n_new),
            "room_type": new_rooms,
            "predicted_price": np.round(new_prices, 2)})

    return baseline_table, new_table


def detect_prediction_column(columns: list[str]) -> str:
    preferred = ["predicted_price", "prediction", "predictions", "y_pred", "pred"]
    lower_map = {col.lower(): col for col in columns}
    for candidate in preferred:
        if candidate in lower_map:
            return lower_map[candidate]
    return columns[-1]


def compute_summary(series: pd.Series) -> dict[str, float]:
    clean = series.dropna()
    return {
        "Количество объектов": int(clean.shape[0]),
        "Среднее": float(clean.mean()),
        "Станд. отклонение": float(clean.std()),
        "Минимум": float(clean.min()),
        "25% квантиль": float(clean.quantile(0.25)),
        "Медиана (50%)": float(clean.median()),
        "75% квантиль": float(clean.quantile(0.75)),
        "Максимум": float(clean.max())}


def main() -> None:
    st.title("Анализ результатов инференса модели прогнозирования стоимости аренды")
    st.markdown("Локальный инструмент для проверки предсказаний модели, оценки описательных статистик и сравнения распределения новой выборки с базовой (эталонной).")

    with st.sidebar:
        st.header("Источник данных")
        data_mode = st.radio(
            "Режим работы",
            options=["Загрузить CSV-файлы", "Демонстрационные данные"],
            index=0)

        demo_baseline, demo_new = generate_sample_data()

        if data_mode == "Загрузить CSV-файлы":
            new_file = st.file_uploader(
                "Новая выборка с предсказаниями (CSV)",
                type=["csv"],
                key="new_csv")
            base_file = st.file_uploader(
                "Базовая выборка для сравнения (CSV, опционально)",
                type=["csv"],
                key="base_csv")

            st.divider()
            st.caption("Примеры CSV-файлов для проверки загрузки:")
            st.download_button(
                label="Скачать пример новой выборки",
                data=demo_new.to_csv(index=False).encode("utf-8"),
                file_name="new_predictions.csv",
                mime="text/csv")
            st.download_button(
                label="Скачать пример базовой выборки",
                data=demo_baseline.to_csv(index=False).encode("utf-8"),
                file_name="baseline_predictions.csv",
                mime="text/csv")

            if new_file is None:
                st.info("Загрузите CSV-файл новой выборки в боковой панели или выберите демонстрационный режим.")
                return

            new_data = pd.read_csv(new_file)
            base_data = pd.read_csv(base_file) if base_file is not None else None
        else:
            new_data = demo_new
            base_data = demo_baseline
            st.info("Используются встроенные подготовленные выборки.")

    numeric_cols_new = new_data.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols_new:
        st.error("В загруженном CSV-файле не найдено ни одной числовой колонки с предсказаниями.")
        return

    with st.sidebar:
        st.header("Настройки анализа")
        default_col = detect_prediction_column(numeric_cols_new)
        pred_col = st.selectbox(
            "Колонка предсказаний (новая выборка)",
            options=numeric_cols_new,
            index=numeric_cols_new.index(default_col))

        base_pred_col = None
        if base_data is not None:
            numeric_cols_base = base_data.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols_base:
                default_base_col = (
                    pred_col
                    if pred_col in numeric_cols_base
                    else detect_prediction_column(numeric_cols_base))
                base_pred_col = st.selectbox(
                    "Колонка предсказаний (базовая выборка)",
                    options=numeric_cols_base,
                    index=numeric_cols_base.index(default_base_col))

        bins_count = st.slider("Количество интервалов гистограммы", min_value=10, max_value=80, value=35)
        clip_outliers = st.checkbox("Ограничить график 99-м перцентилем (убрать редкие выбросы)", value=True)
    new_preds = new_data[pred_col].dropna()
    if new_preds.empty:
        st.error("Выбранная колонка предсказаний не содержит значений.")
        return

    base_preds = base_data[base_pred_col].dropna() if (base_data is not None and base_pred_col) else None

    st.subheader("1. Сводные показатели инференса")
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Количество объектов (новая)", f"{len(new_preds):,}".replace(",", " "))

    mean_new = float(new_preds.mean())
    if base_preds is not None and not base_preds.empty:
        mean_base = float(base_preds.mean())
        mean_diff = mean_new - mean_base
        col2.metric("Среднее предсказание", f"{mean_new:.2f}", delta=f"{mean_diff:+.2f} к базе")
    else:
        col2.metric("Среднее предсказание", f"{mean_new:.2f}")

    median_new = float(new_preds.median())
    if base_preds is not None and not base_preds.empty:
        median_base = float(base_preds.median())
        median_diff = median_new - median_base
        col3.metric("Медиана предсказаний", f"{median_new:.2f}", delta=f"{median_diff:+.2f} к базе")
    else:
        col3.metric("Медиана предсказаний", f"{median_new:.2f}")

    col4.metric("Стандартное отклонение", f"{float(new_preds.std()):.2f}")

    st.subheader("2. Описательные статистики распределений")
    stats_dict = {"Новая выборка": compute_summary(new_preds)}
    if base_preds is not None and not base_preds.empty:
        stats_dict["Базовая выборка"] = compute_summary(base_preds)

    stats_table = pd.DataFrame(stats_dict)
    if "Базовая выборка" in stats_table.columns:
        stats_table["Разница (Новая - Базовая)"] = (stats_table["Новая выборка"] - stats_table["Базовая выборка"])
    st.dataframe(stats_table.round(2), use_container_width=True)

    possible_targets = [c for c in ["price", "target", "actual", "y_true"] if
                        c in new_data.columns and c != pred_col]
    if possible_targets:
        target_col = possible_targets[0]
        valid_pairs = new_data[[target_col, pred_col]].dropna()
        if not valid_pairs.empty:
            y_true = valid_pairs[target_col].to_numpy()
            y_hat = valid_pairs[pred_col].to_numpy()
            mae = float(np.mean(np.abs(y_true - y_hat)))
            rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
            ss_res = float(np.sum((y_true - y_hat) ** 2))
            ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

            st.subheader(f"Метрики качества по колонке '{target_col}'")
            m1, m2, m3 = st.columns(3)
            m1.metric("MAE", f"{mae:.2f}")
            m2.metric("RMSE", f"{rmse:.2f}")
            m3.metric("R2", f"{r2:.4f}")

    st.subheader("3. Визуальный анализ и сравнение выборок")

    if clip_outliers:
        upper_bound = float(new_preds.quantile(0.99))
        if base_preds is not None and not base_preds.empty:
            upper_bound = max(upper_bound, float(base_preds.quantile(0.99)))
        new_plot = new_preds[new_preds <= upper_bound]
        base_plot = base_preds[base_preds <= upper_bound] if (
                    base_preds is not None and not base_preds.empty) else None
    else:
        new_plot = new_preds
        base_plot = base_preds

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("**Распределение предсказаний (гистограмма плотности)**")
        fig_hist, ax_hist = plt.subplots(figsize=(7, 4.2))
        if base_plot is not None and not base_plot.empty:
            ax_hist.hist(
                base_plot,
                bins=bins_count,
                density=True,
                alpha=0.45,
                color="#6c757d",
                edgecolor="white",
                label="Базовая выборка")
        ax_hist.hist(
            new_plot,
            bins=bins_count,
            density=True,
            alpha=0.55,
            color="#1f77b4",
            edgecolor="white",
            label="Новая выборка")
        ax_hist.axvline(
            mean_new,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.4,
            label=f"Среднее новой: {mean_new:.1f}")
        if base_preds is not None and not base_preds.empty:
            ax_hist.axvline(
                float(base_preds.mean()),
                color="#495057",
                linestyle=":",
                linewidth=1.4,
                label=f"Среднее базовой: {base_preds.mean():.1f}")
        ax_hist.set_xlabel("Предсказанное значение")
        ax_hist.set_ylabel("Плотность")
        ax_hist.grid(axis="y", linestyle="--", alpha=0.35)
        ax_hist.legend(frameon=True)
        fig_hist.tight_layout()
        st.pyplot(fig_hist)
        plt.close(fig_hist)

    with chart_col2:
        st.markdown("**Сравнение медиан и разброса (Boxplot)**")
        fig_box, ax_box = plt.subplots(figsize=(7, 4.2))
        if base_plot is not None and not base_plot.empty:
            box_values = [base_plot.to_numpy(), new_plot.to_numpy()]
            box_labels = ["Базовая выборка", "Новая выборка"]
            colors = ["#adb5bd", "#4c9be8"]
        else:
            box_values = [new_plot.to_numpy()]
            box_labels = ["Новая выборка"]
            colors = ["#4c9be8"]

        bp = ax_box.boxplot(box_values, tick_labels=box_labels, patch_artist=True, widths=0.45)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        for median_line in bp["medians"]:
            median_line.set_color("#111111")
            median_line.set_linewidth(1.8)

        ax_box.set_ylabel("Предсказанное значение")
        ax_box.grid(axis="y", linestyle="--", alpha=0.35)
        fig_box.tight_layout()
        st.pyplot(fig_box)
        plt.close(fig_box)

    st.markdown("**Сравнение по квантилям распределения (10% — 90%)**")
    quantiles = np.linspace(0.1, 0.9, 9)
    q_labels = [f"Q{int(round(q * 100))}" for q in quantiles]
    new_q_vals = [float(new_preds.quantile(q)) for q in quantiles]

    fig_q, ax_q = plt.subplots(figsize=(10, 3.6))
    x_pos = np.arange(len(q_labels))
    if base_preds is not None and not base_preds.empty:
        base_q_vals = [float(base_preds.quantile(q)) for q in quantiles]
        width = 0.36
        ax_q.bar(x_pos - width / 2, base_q_vals, width=width, color="#868e96", label="Базовая выборка")
        ax_q.bar(x_pos + width / 2, new_q_vals, width=width, color="#1f77b4", label="Новая выборка")
    else:
        ax_q.bar(x_pos, new_q_vals, width=0.45, color="#1f77b4", label="Новая выборка")

    ax_q.set_xticks(x_pos)
    ax_q.set_xticklabels(q_labels)
    ax_q.set_ylabel("Предсказанное значение")
    ax_q.grid(axis="y", linestyle="--", alpha=0.35)
    ax_q.legend(frameon=True)
    fig_q.tight_layout()
    st.pyplot(fig_q)
    plt.close(fig_q)

    with st.expander("Предпросмотр загруженной таблицы (первые 20 строк)"):
        st.dataframe(new_data.head(20), use_container_width=True)

if __name__ == "__main__":
    main()