from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

raw = pd.read_csv("data/galaxies.csv.gz", dtype={"objid": str})
assert raw.objid.notna().all()
print("Строк с повторяющимся OBJID:", raw.objid.duplicated(keep=False).sum())
names = {1: "Ранний тип", 4: "Поздний тип", 3: "Слияния"}
colors = {1: "#ac4439", 4: "#26689a", 3: "#598045"}
valid = np.isfinite(raw[["g", "i"]]).all(axis=1) & (raw[["g", "i"]] > 0).all(axis=1)
assert not (raw.groupby("objid")[["g", "i", "morphology"]].nunique() > 1).any().any()
data = raw.loc[valid & raw.morphology.isin(names)].drop_duplicates("objid").copy()
data["color"] = data.g - data.i
print("В каталоге:", len(raw), "с пригодной фотометрией:", valid.sum(), "в трёх группах:", len(data))
print(raw.morphology.value_counts().sort_index())
stats = data.groupby("morphology").color.agg(n="size", q1=lambda x: x.quantile(.25),
                                              median="median", q3=lambda x: x.quantile(.75))
print(stats.rename(index=names).round(3))
Path("figures").mkdir(exist_ok=True)
def finish(fig, filename):
    fig.tight_layout()
    fig.savefig(Path("figures") / filename, dpi=120, bbox_inches="tight")
    plt.show()
    plt.close(fig)

# Блок с построением диаграммы "цвет-светимость"

from scipy.integrate import cumulative_trapezoid
from sklearn.model_selection import train_test_split

z = data.redshift.to_numpy()
assert np.isfinite(z).all() and (z > 0).all()
grid = np.linspace(0, z.max(), 4097)
integral = cumulative_trapezoid(1 / np.sqrt(.3*(1+grid)**3 + .7), grid, initial=0)
distance_mpc = (1+z) * (299792.458/70) * np.interp(z, grid, integral)
data["M_i"] = data.i - 5*np.log10(distance_mpc) - 25
visible = data.loc[data.i.between(11.5, 18.5) & data.color.between(-.5, 2.4)]
points, _ = train_test_split(visible, train_size=20_000, stratify=visible.morphology, random_state=42)
centres = np.floor(data.M_i * 2) / 2 + .25
medians = data.groupby(["morphology", centres.rename("centre")]).color.agg(["size","median"])
fig, ax = plt.subplots(figsize=(9, 5.5))
for kind, style in [(4, "--"), (1, "-"), (3, ":")]:
    sample = points[points.morphology == kind]
    ax.scatter(sample.M_i, sample.color, s=6, alpha=.19, color=colors[kind], linewidths=0)
    trend = medians.loc[kind].query("size >= 30")
    ax.plot(trend.index, trend["median"], style, color=colors[kind], linewidth=2.6,
            label=f"{names[kind]} · {len(sample):,}".replace(",", " "), zorder=5)
ax.set(xlabel="Абсолютная величина Mᵢ, зв. вел. (слева — более светимые)",
       ylabel="Наблюдаемый цвет g − i, зв. вел.", title="Цвет и светимость галактик Galaxy Zoo")
ax.legend(title="Тип и число галактик", frameon=False)
assert sum(len(series.get_offsets()) for series in ax.collections) == 20_000
finish(fig, "color_magnitude.png")


# Сравнение при исходной яркости


data["bin_start"] = np.floor(data.i * 2) / 2
groups = data.groupby(["morphology", "bin_start"]).color.agg(n="size", median="median")
reliable = groups[groups.n >= 30].reset_index()
table = reliable.pivot(index="bin_start", columns="morphology", values="median")
comparison = table[[1,4]].dropna().copy()
comparison["difference"] = comparison[1] - comparison[4]
print(comparison.round(3).to_string())
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(comparison.index+.25, comparison.difference, width=.4, color="#794857")
ax.axhline(0, color="#303030", linewidth=.8)
ax.set(xlabel="Середина интервала i, зв. вел.", ylabel="Разность медиан g − i, зв. вел.", title="Ранние и поздние типы при сходной видимой яркости")
finish(fig, "difference.png")

# Различие ранних и поздних типов галактик по цвету

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

def fit_relu(objects, columns):
    network = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16,), activation="relu", solver="adam", max_iter=300, random_state=42))
    weights = compute_sample_weight("balanced", objects.morphology)
    return network.fit(objects[columns], objects.morphology, mlpclassifier__sample_weight=weights)

binary = data[data.morphology.isin([1,4])]
train, test = train_test_split(binary, test_size=.25, stratify=binary.morphology, random_state=42)
reference = LogisticRegression(class_weight="balanced").fit(train[["color"]], train.morphology)
print("Регрессия (ориентир):", balanced_accuracy_score(test.morphology, reference.predict(test[["color"]])))
model = fit_relu(train, ["color"])
pred = model.predict(test[["color"]])
print("Обучение / тест:", len(train), len(test))
print(f"Сбалансированная точность: {balanced_accuracy_score(test.morphology, pred):.1%}")
print("Строки: фактический тип, столбцы: прогноз. Порядок: ранний, поздний.")
print(confusion_matrix(test.morphology, pred, labels=[1,4]))

# Как форма галактики меняет ее цвет

structure = pd.read_csv("data/gz2_structure.csv.gz", dtype={"objid": str})
assert structure.objid.is_unique
matched = binary.merge(structure, on="objid", validate="1:1")
valid_shape = (matched.r50 > 0) & (matched.r90 >= matched.r50) & matched.fracdev.between(0, 1)
matched = matched.loc[valid_shape].copy()
matched["concentration"] = matched.r90 / matched.r50
train2 = matched[matched.objid.isin(train.objid)]
test2 = matched[matched.objid.isin(test.objid)]
assert len(train2) + len(test2) == len(matched)
print("Совпадения в каталогах (все типы):", len(structure))
print("Пригодно объектов двух типов:", len(matched), "Обучение / тест:", len(train2), len(test2))
print(matched.groupby("morphology")[["color","concentration","fracdev"]].median().rename(index=names).round(3))


# Проверка модели

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

def regression():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))

features = ["color", "concentration", "fracdev"]
variants = [
    ("Регрессия: цвет", ["color"], regression()),
    ("Регрессия: структура", features[1:], regression()),
    ("Регрессия: цвет и структура", features, regression()),
    ("Лес: цвет и структура", features, RandomForestClassifier(
        n_estimators=180, min_samples_leaf=12, class_weight="balanced", random_state=42, n_jobs=2)),
]
results = []
for title, columns, classifier in variants:
    classifier.fit(train2[columns], train2.morphology)
    predicted = classifier.predict(test2[columns])
    recalls = recall_score(test2.morphology, predicted, labels=[1,4], average=None)
    results.append([title, balanced_accuracy_score(test2.morphology,predicted), *recalls])
for title, columns in [("ReLU: цвет", ["color"]), ("ReLU: цвет и структура", features)]:
    network = fit_relu(train2, columns)
    predicted = network.predict(test2[columns])
    recalls = recall_score(test2.morphology, predicted, labels=[1,4], average=None)
    results.append([title, balanced_accuracy_score(test2.morphology, predicted), *recalls])
scores = pd.DataFrame(results, columns=["Метод","Сбалансированная точность","Ранний тип","Поздний тип"]).set_index("Метод")
print((scores*100).round(2))
fig, ax = plt.subplots(figsize=(8, 4.7))
bars = ax.barh(scores.index, scores.iloc[:,0]*100, color=["#879198","#52798c","#794857","#386d69","#9482b3","#645587"])
ax.bar_label(bars, fmt="%.1f%%", padding=4)
ax.axvline(50, linestyle="--", color="#595959", label="Постоянный прогноз")
ax.set(xlim=(0,100), xlabel="Сбалансированная точность, %", title="Морфология галактик: сравнение на одних объектах")
ax.legend(loc="lower left", bbox_to_anchor=(0,1.08), frameon=False, fontsize=8)
finish(fig, "multifeature.png")


     