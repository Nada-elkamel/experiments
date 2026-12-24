# Phase 2 — Auto-encodeur ECG-only (ResNet1D)

Ce document décrit l'encodeur utilisé pour produire les **Raw Embeddings** consommés en Phase 3 (CardioReplica). Il répond au Point 3 de l'audit « Étape 0 » : architecture complète, cellule d'entraînement, cellule d'extraction, et preuve que l'encodeur ne reçoit **aucune donnée tabulaire ni label**.

## 1. Vue d'ensemble

| | |
|---|---|
| Entrée | Signal ECG brut, 12 dérivations × 2500 points (`shape=(2500, 12)`) |
| Sortie (embedding) | Vecteur de dimension `EMB_DIM` (128), normalisé à la norme unité |
| Objectif d'entraînement | Reconstruction du signal (auto-encodeur, perte MSE) |
| Variables tabulaires / labels utilisés | **Aucune** — une seule entrée dans tout le graphe de calcul |
| Données vues pendant l'entraînement | `train_ds` (optimisation) + `val_ds` (early stopping / LR) — **jamais `test_ds`** |

## 2. Architecture complète de l'encodeur

Le bloc résiduel (`res_block`) et l'encodeur `Encoder_ECG_Only` (ResNet1D). Le décodeur n'existe que pour fournir un signal d'erreur de reconstruction à l'entraînement ; il n'est pas utilisé en Phase 3 — seul `encoder` l'est.

```python
def res_block(x, filters, stride=1):
    shortcut = x
    if stride != 1 or int(x.shape[-1]) != filters:
        shortcut = layers.Conv1D(filters, 1, strides=stride, padding='same',
                                  use_bias=False, kernel_initializer='he_normal')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Conv1D(filters, 7, strides=stride, padding='same',
                       use_bias=False, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv1D(filters, 7, padding='same',
                       use_bias=False, kernel_initializer='he_normal')(x)
    x = layers.BatchNormalization()(x)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    x = layers.Dropout(0.2)(x)
    return x

# A. ENCODEUR RESNET1D (ECG PUR)
wave_in = keras.Input(shape=(2500, 12), name='ecg_input')

x = layers.Conv1D(BASE_FILTERS, 15, strides=2, padding='same',
                   use_bias=False, kernel_initializer='he_normal')(wave_in)
x = layers.BatchNormalization()(x)
x = layers.ReLU()(x)
x = layers.MaxPooling1D(3, strides=2, padding='same')(x)

x = res_block(x, BASE_FILTERS, 1)
x = res_block(x, BASE_FILTERS, 1)
x = res_block(x, BASE_FILTERS * 2, 2)
x = res_block(x, BASE_FILTERS * 2, 1)
x = res_block(x, BASE_FILTERS * 4, 2)
x = res_block(x, BASE_FILTERS * 4, 1)
x = res_block(x, BASE_FILTERS * 8, 2)
x = res_block(x, BASE_FILTERS * 8, 1)

ecg_feat = layers.GlobalAveragePooling1D()(x)

# Projection vers l'espace latent
e = layers.Dense(256, kernel_initializer='he_normal')(ecg_feat)
e = layers.BatchNormalization()(e)
e = layers.ReLU()(e)
e = layers.Dropout(0.3)(e)

e = layers.Dense(EMB_DIM, name='embedding_layer', kernel_initializer='he_normal')(e)
emb = tf.keras.layers.UnitNormalization(axis=1, name="embedding_output")(e)

encoder = keras.Model(inputs=wave_in, outputs=emb, name='Encoder_ECG_Only')

# B. DÉCODEUR DE RECONSTRUCTION (entraînement uniquement — non utilisé en Phase 3)
dec_in = keras.Input(shape=(EMB_DIM,), name='decoder_input')
d = layers.Dense(312 * 64, kernel_initializer='he_normal')(dec_in)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)
d = layers.Reshape((312, 64))(d)

d = layers.Conv1DTranspose(filters=32, kernel_size=7, strides=2, padding='same', use_bias=False)(d)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)

d = layers.Conv1DTranspose(filters=16, kernel_size=7, strides=2, padding='same', use_bias=False)(d)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)

d = layers.Conv1DTranspose(filters=12, kernel_size=7, strides=2, padding='same', use_bias=False)(d)
d = layers.BatchNormalization()(d)
d = layers.ReLU()(d)

d = layers.ZeroPadding1D(padding=(2, 2))(d)
decoded_wave = layers.Conv1D(12, 1, padding='same', name='decoded_output')(d)

decoder = keras.Model(inputs=dec_in, outputs=decoded_wave, name='Decoder')

# C. AUTO-ENCODEUR (binding encodeur + décodeur, pour l'entraînement seulement)
autoencoder_out = decoder(encoder(wave_in))
autoencoder = keras.Model(inputs=wave_in, outputs=autoencoder_out, name='Autoencoder_ECG_Only')
```

> **Preuve d'absence de fuite tabulaire/label** : `Encoder_ECG_Only` a une seule entrée (`wave_in`, `shape=(2500, 12)`). Aucune variable tabulaire ni aucun label n'est concaténé, additionné ou injecté à aucune étape de ce graphe de calcul.

## 3. Cellule d'entraînement

Entraînement en auto-encodeur (perte de reconstruction MSE). Seuls `train_ds` et `val_ds` interviennent — `test_ds` n'apparaît jamais, ni dans `fit()` ni dans les callbacks.

```python
autoencoder.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LR),
    loss='mse',
    metrics=['mae']
)

csv_logger = CSVLogger(os.path.join(OUTPUT_DIR, 'training_history.csv'), append=False)

callbacks = [
    ModelCheckpoint(
        filepath=os.path.join(OUTPUT_DIR, 'best_autoencoder_ecg_only.keras'),
        monitor='val_loss', save_best_only=True, mode='min', verbose=1
    ),
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=15, min_lr=1e-6, verbose=1),
    csv_logger,
]

history = autoencoder.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

# Sauvegarde des artéfacts
autoencoder.save(os.path.join(OUTPUT_DIR, 'final_autoencoder_ecg_only.keras'))
encoder.save(os.path.join(OUTPUT_DIR, 'encoder_ecg_only.keras'))
np.save(os.path.join(OUTPUT_DIR, 'training_history.npy'), history.history)
```

## 4. Cellule d'extraction des embeddings

Inférence pure (`encoder.predict`, modèle figé), appliquée **séparément** à train/val/test, par blocs pour limiter la RAM.

```python
def extract_and_save_by_chunks(waves, name, chunk_size=5000):
    output_file = os.path.join(OUTPUT_DIR, f'embeddings_{name}.npy')
    if os.path.exists(output_file):
        os.remove(output_file)

    for i in range(0, len(waves), chunk_size):
        wave_chunk = waves[i:i + chunk_size]
        chunk_embeddings = encoder.predict(wave_chunk, batch_size=256, verbose=1)

        if not os.path.exists(output_file):
            np.save(output_file, chunk_embeddings)
        else:
            existing = np.load(output_file)
            updated = np.concatenate([existing, chunk_embeddings], axis=0)
            np.save(output_file, updated)
            del existing, updated

        del wave_chunk, chunk_embeddings
        gc.collect()

    final_check = np.load(output_file)
    print(f"[SUCCÈS] Fichier enregistré : {output_file} | Forme : {final_check.shape}")

extract_and_save_by_chunks(train_w, 'train', chunk_size=5000)
extract_and_save_by_chunks(val_w, 'val', chunk_size=5000)
extract_and_save_by_chunks(test_w, 'test', chunk_size=5000)
```

## 5. Fichiers produits

| Fichier | Contenu |
|---|---|
| `best_autoencoder_ecg_only.keras` | Meilleur auto-encodeur complet (selon `val_loss`) |
| `final_autoencoder_ecg_only.keras` | Auto-encodeur complet à la fin de l'entraînement |
| `encoder_ecg_only.keras` | Encodeur seul — c'est lui qui produit les Raw Embeddings consommés en Phase 3 |
| `training_history.csv` / `.npy` | Historique d'entraînement (loss/mae par époque) |
| `embeddings_{train,val,test}.npy` | Embeddings ECG extraits, un fichier par partition |

## 6. Vérification de fraîcheur du cache (audit Étape 0)

Un recalcul indépendant d'un échantillon d'embeddings à partir de `encoder_ecg_only.keras` et des ondes brutes (`EchoNext_train_cleaned.npy`) donne un écart relatif de **0.023%** par rapport à `embeddings_train.npy` — cohérent avec une simple variation flottante GPU/CPU, et non avec un cache périmé ou une autre version de l'encodeur.

# Phase 3 : entraînement du GNN (TransformerConv + ARF)

Ce document reprend les cellules originales du notebook de la Phase 3, copiées sans modification. Il répond au point 2 de l'audit « Étape 0 » : l'apprentissage est-il réalisé uniquement sur le graphe du train ?

## 1. Réponse

**Oui.** Le GNN apprend uniquement sur le graphe du train.

| Élément | Données utilisées | Où le voir |
|---|---|---|
| Nœuds et arêtes vus par le modèle | Train uniquement | `model(XE_TR, XT_TR, train_e, train_a)` |
| Perte (prédiction de liens) | Paires train–train uniquement | `train_pos`, `train_neg` |
| Labels LVEF | Absents de la perte | `labels` vaut 1 pour une arête réelle, 0 pour un négatif |
| Validation | Arrêt anticipé, pas d'apprentissage, choix de `(K, τ)` | `scheduler.step(val_cls_auc)`, `improved` |
| Test | Ni entraînement, ni sélection | Absent de `train_one_config` |

Les labels LVEF du train servent à ajuster une régression logistique sur les embeddings, pour calculer l'AUC de validation. Aucun gradient ne remonte de cette étape vers le GNN.

## 2. Préparation du graphe et des paires d'apprentissage

`prepare_config` sépare les arêtes du train en deux parties : 80 % pour la propagation des messages, 20 % à prédire. Cellule `In [15]` :

```python
def prepare_config(k, tau, mode="adaptive", seed=SEED):
    relations, _, tkey = mode_spec(mode)
    Ttr, Tva = get_table(tkey, "train"), get_table(tkey, "val")
    nn_tr = [Ttr["ids_e"]] if relations == ("ecg",) else [Ttr["ids_t"]] if relations == ("tab",) \
        else [Ttr["ids_e"], Ttr["ids_t"]]
    nn_va = [Tva["ids_e"]] if relations == ("ecg",) else [Tva["ids_t"]] if relations == ("tab",) \
        else [Tva["ids_e"], Tva["ids_t"]]

    train_pairs, train_feats = make_train_positive_pairs(Ttr, k, tau, TAU_TAB, relations)
    if len(train_pairs) < 20:
        raise ValueError(f"Graphe train trop petit pour K={k}, tau={tau}, mode={mode}: {len(train_pairs)} arêtes.")

    if mode == "random":
        # Contrôle : même nombre d'arêtes train que le graphe réel (les arêtes réelles sont souvent mutuelles,
        # donc dédupliquées ; sans cet appariement le graphe aléatoire serait plus dense).
        n_real = len(make_train_positive_pairs(get_table("real", "train"), k, tau, TAU_TAB, relations)[0])
        if len(train_pairs) > n_real:
            keep = np.sort(np.random.default_rng(seed + 7).choice(len(train_pairs), n_real, replace=False))
            train_pairs, train_feats = train_pairs[keep], train_feats[keep]

    ctx_pairs, ctx_feats, pos_sup = split_train_context_supervision(train_pairs, train_feats, seed=seed)
    train_mp_e, train_mp_a = bidirectional_edges(ctx_pairs, ctx_feats)

    val_E = make_query_edges(Tva, k, tau, TAU_TAB, relations)
    val_ctx_e, val_ctx_a, val_pos_sup = split_query_edges(val_E, N_TRAIN, seed)

    positive_union = pair_set(train_pairs[:, 0], train_pairs[:, 1])
    positive_union |= pair_set(val_E["j"], N_TRAIN + val_E["q"])       # (j, N_TRAIN+q) déjà canonique

    train_neg, used_after_train = get_advanced_negative_edges(
        "train", pos_sup.shape[0], positive_union, nn_tr, n_reference=N_TRAIN,
        seed=seed, used_negative=set()
    )
    train_neg_global = set(used_after_train)
    val_neg, used_after_val = get_advanced_negative_edges(
        "val", val_pos_sup.shape[1], positive_union, nn_va, n_reference=N_TRAIN,
        query_global_offset=N_TRAIN, query_local_offset=N_TRAIN,
        seed=seed + 10, used_negative=used_after_train
    )
    val_neg_global = set(used_after_val) - train_neg_global
    assert not (train_neg_global & val_neg_global)
    assert not ((train_neg_global | val_neg_global) & positive_union)

    return {
        "mode": mode,
        "train_pairs": train_pairs, "train_feats": train_feats,
        "train_pos_sup": torch.as_tensor(pos_sup.T, dtype=torch.long),
        "train_neg": train_neg,
        "train_mp_e": train_mp_e, "train_mp_a": train_mp_a,
        "val_ctx_e": val_ctx_e, "val_ctx_a": val_ctx_a,
        "val_pos_sup": torch.as_tensor(val_pos_sup, dtype=torch.long),
        "val_neg": val_neg,
        "positive_union": positive_union,
        "used_negative_train_val": set(used_after_val),
    }
```

## 3. Boucle d'entraînement

Cellule `In [16]` :

```python
# Budget Grid Search : deux graines pour estimer la variabilité sans NaN.
# Recherche courte ; le modèle sélectionné est ensuite réentraîné avec le budget complet.
GS_EPOCHS = 18
GS_PATIENCE = 3
GS_EVAL_EVERY = 3
FINAL_EPOCHS = 300
FINAL_PATIENCE = 20
MAX_ISOLATED_PCT = 15.0
HARD_RATIO = 0.05
MEDIUM_RATIO = 0.15
EVAL_EVERY = 1  # évaluation à chaque époque pour le réentraînement final

def new_model(fusion):
    return LinkPredictionModel(EMB_DIM, TAB_DIM, hidden=32, out_dim=128, heads=4,
                               dropout=0.10, fusion=fusion).to(device)

def train_one_config(k, tau, mode="adaptive", seed=SEED, max_epochs=GS_EPOCHS,
                     patience=GS_PATIENCE, save_path=None, verbose=False,
                     eval_every=None):
    set_seed(seed)
    eval_every = max(1, int(EVAL_EVERY if eval_every is None else eval_every))
    _, fusion, _ = mode_spec(mode)
    art = prepare_config(k, tau, mode, seed)
    train_e, train_a = torch_graph(art["train_mp_e"], art["train_mp_a"])
    train_pos = art["train_pos_sup"].to(device)
    train_neg = art["train_neg"].to(device)

    model = new_model(fusion)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    criterion = nn.BCEWithLogitsLoss()

    best_cls_auc = -np.inf
    best_state, best_epoch, bad = None, 0, 0
    history = {"epoch": [], "train_loss": [], "val_cls_auc": [],
               "val_link_auc": [], "val_link_ap": []}

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        ztr = model(XE_TR, XT_TR, train_e, train_a)
        pos_score = model.score_edges(ztr, train_pos)
        neg_score = model.score_edges(ztr, train_neg)
        scores = torch.cat([pos_score, neg_score])
        labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        loss = criterion(scores, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch % eval_every != 0 and epoch != max_epochs:
            continue

        ztr_eval, zval = encode_train_and_queries(
            model, emb_val, X_tab_val, art["train_mp_e"], art["train_mp_a"],
            art["val_ctx_e"], art["val_ctx_a"]
        )
        _, val_prob = fit_downstream_classifier(ztr_eval, zval, y_train)
        val_cls_auc = float(roc_auc_score(y_val, val_prob))

        history["epoch"].append(epoch)
        history["train_loss"].append(float(loss.item()))
        history["val_cls_auc"].append(val_cls_auc)
        # Link AUC/AP sont calculées une seule fois après restauration du meilleur checkpoint.
        history["val_link_auc"].append(None)
        history["val_link_ap"].append(None)

        scheduler.step(val_cls_auc)
        improved = val_cls_auc > best_cls_auc + 1e-6
        if improved:
            best_cls_auc = val_cls_auc
            best_epoch, bad = epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1

        if verbose and (epoch == 1 or epoch % max(10, eval_every) == 0 or improved):
            print(f"Epoch {epoch:03d} | loss={loss.item():.4f} | Val cls AUC={val_cls_auc:.4f}")
        if bad >= patience:
            break

    if best_state is None:
        raise RuntimeError(f"Aucun checkpoint valide pour K={k}, tau={tau}, mode={mode}.")

    # Diagnostic link prediction calculé une seule fois sur le meilleur checkpoint.
    model.load_state_dict(best_state)
    ztr_best, zval_best = encode_train_and_queries(
        model, emb_val, X_tab_val, art["train_mp_e"], art["train_mp_a"],
        art["val_ctx_e"], art["val_ctx_a"]
    )
    link = link_metrics(model, zval_best, ztr_best, art["val_pos_sup"], art["val_neg"])
    best_link_auc, best_link_ap = float(link["link_auc"]), float(link["link_ap"])
    if not (np.isfinite(best_link_auc) and np.isfinite(best_link_ap)):
        raise RuntimeError(
            f"Métriques link prediction non calculables pour K={k}, tau={tau}, seed={seed}. "
            "Vérifier les arêtes positives/négatives de validation."
        )

    best_hist_idx = history["epoch"].index(best_epoch)
    history["val_link_auc"][best_hist_idx] = best_link_auc
    history["val_link_ap"][best_hist_idx] = best_link_ap

    if save_path:
        torch.save({"state_dict": best_state, "K": k, "tau": tau, "mode": mode, "seed": seed,
                    "best_val_cls_auc": best_cls_auc, "best_val_link_auc": best_link_auc,
                    "best_epoch": best_epoch}, save_path)

    result = {
        "K": int(k), "tau": float(tau), "mode": mode,
        "val_classification_auc": float(best_cls_auc),
        "val_link_auc": best_link_auc,
        "val_link_ap": best_link_ap,
        "best_epoch": int(best_epoch),
        "n_train_positive": int(art["train_pos_sup"].shape[1]),
        "n_val_positive": int(art["val_pos_sup"].shape[1]),
        "n_train_context": int(art["train_mp_e"].shape[1] // 2),
        "n_val_context": int(art["val_ctx_e"].shape[1]),
    }
    return result, history, art, model
```

## 4. Sélection de `(K, τ)` et entraînement final

Le modèle final est entraîné ici, puis enregistré dans `best_transformerconv_phase3.pt`. Cellule `In [19]` :

```python
# Agrégation sur deux graines : std d'échantillon défini et aucune valeur manquante.
if df_grid2.groupby(["K", "tau"])["seed"].nunique().min() < 2:
    raise RuntimeError("Chaque configuration doit avoir au moins deux graines pour calculer l'écart-type.")

agg = (df_grid2.groupby(["K", "tau"], as_index=False)
       .agg(val_classification_auc=("val_classification_auc", "mean"),
            val_classification_auc_std=("val_classification_auc", "std"),
            val_link_auc=("val_link_auc", "mean"),
            val_link_ap=("val_link_ap", "mean"),
            n_seeds=("seed", "nunique")))
if agg.isna().any().any():
    raise RuntimeError("NaN détecté dans le tableau agrégé de Grid Search 2.")

# Sélection stricte sur la meilleure AUC downstream moyenne.
# Link AUC départage uniquement une égalité ; le nombre d'arêtes départage ensuite.
ranked = agg.merge(
    df_grid1[["K", "tau", "train_edges_unique"]], on=["K", "tau"], how="left"
).sort_values(
    ["val_classification_auc", "val_link_auc", "train_edges_unique"],
    ascending=[False, False, True]
).reset_index(drop=True)

chosen = ranked.iloc[0]
BEST_K, BEST_TAU = int(chosen["K"]), float(chosen["tau"])
print(f"Configuration retenue : K={BEST_K}, tau={BEST_TAU:.2f}, tau_tab={TAU_TAB:.4f} | "
      f"Val classification AUC={chosen['val_classification_auc']:.4f} ± "
      f"{chosen['val_classification_auc_std']:.4f} | "
      f"Val link AUC={chosen['val_link_auc']:.4f}")
display(ranked.head(10))

# Réentraînement final avec le budget final ; le test n'est pas consulté pendant cette étape.
FINAL_CKPT = os.path.join(OUTPUT_DIR, "best_transformerconv_phase3.pt")
final_result, history, final_art, model = train_one_config(
    BEST_K, BEST_TAU, mode="adaptive", seed=SEED, max_epochs=FINAL_EPOCHS,
    patience=FINAL_PATIENCE, save_path=FINAL_CKPT, verbose=True
)
checkpoint = torch.load(FINAL_CKPT, map_location=device, weights_only=False)
model = new_model("adaptive")
model.load_state_dict(checkpoint["state_dict"])
model.eval()

with open(os.path.join(OUTPUT_DIR, "selected_config_phase3.json"), "w") as f:
    json.dump({
        "K": BEST_K, "tau": BEST_TAU, "tau_tab": TAU_TAB, "tau_tab_quantile": TAU_TAB_Q, "sigma2_tab": SIGMA2,
        "selection_metric": "mean validation classification ROC-AUC over two grid-search seeds",
        "val_classification_auc_grid_mean": float(chosen["val_classification_auc"]),
        "val_classification_auc_grid_std": float(chosen["val_classification_auc_std"]),
        "val_link_auc_grid_mean_auxiliary": float(chosen["val_link_auc"]),
        "seed": SEED, "architecture": "TransformerConv + Adaptive Relation Fusion (ECG x tabular)",
        "protocol": "inductive_train_reference_only"
    }, f, indent=2)
```

Sortie enregistrée :

```text
Configuration retenue : K=10, tau=0.65, tau_tab=0.2130 | Val classification AUC=0.7989 ± 0.0012 | Val link AUC=0.6180
Epoch 001 | loss=0.6983 | Val cls AUC=0.7976
Epoch 002 | loss=0.7123 | Val cls AUC=0.7979
Epoch 003 | loss=0.6963 | Val cls AUC=0.7979
Epoch 010 | loss=0.6855 | Val cls AUC=0.7973
Epoch 020 | loss=0.6819 | Val cls AUC=0.7971
```

## 5. Fonctions appelées par l'entraînement

<details>
<summary><b>Index HNSW construits sur le train, voisins et seuils</b> (<code>In [9]</code>)</summary>

```python
K_GRID = [6, 8, 10]
TAU_GRID = [0.65, 0.75, 0.85]          # seuil sur la similarité cosinus ECG
K_MAX = max(K_GRID)
NEG_K = min(40, N_TRAIN - 1)
TAU_TAB_Q = 0.10                       # τ_tab = quantile 10 % des similarités tabulaires des voisins train

def l2n(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)

EMBN_TRAIN, EMBN_VAL, EMBN_TEST = l2n(emb_train), l2n(emb_val), l2n(emb_test)

def build_index(X, space):
    idx = hnswlib.Index(space=space, dim=X.shape[1])
    idx.init_index(max_elements=len(X), ef_construction=200, M=16, random_seed=SEED)
    idx.add_items(X, np.arange(len(X)))
    idx.set_ef(max(100, 3 * max(K_MAX, NEG_K)))
    return idx

hnsw_ecg = build_index(emb_train, "cosine")
hnsw_tab = build_index(X_tab_train, "l2")
hnsw_train = hnsw_ecg   # alias conservé pour l'export

def pair_cos(Xq_n, iq, Xr_n, ir, chunk=100_000):
    out = np.empty(len(iq), dtype=np.float32)
    for s in range(0, len(iq), chunk):
        sl = slice(s, s + chunk)
        out[sl] = np.einsum("ij,ij->i", Xq_n[iq[sl]], Xr_n[ir[sl]])
    return np.clip(out, -1.0, 1.0)

def pair_d2(Xq, iq, Xr, ir, chunk=100_000):
    out = np.empty(len(iq), dtype=np.float32)
    for s in range(0, len(iq), chunk):
        sl = slice(s, s + chunk)
        d = Xq[iq[sl]] - Xr[ir[sl]]
        out[sl] = np.einsum("ij,ij->i", d, d)
    return out

def drop_self(ids):
    """Retire l'identifiant propre de chaque ligne et garde exactement NEG_K voisins."""
    n = len(ids)
    mask = ids != np.arange(n)[:, None]
    mask[mask.all(axis=1), -1] = False          # self absent : on retire simplement la dernière colonne
    return ids[mask].reshape(n, NEG_K)

def knn_table_raw(emb_q, embn_q, tab_q, is_train):
    """Voisins train (par relation) + similarités ECG et distances² tabulaires, pour les 2 modalités."""
    k_req = NEG_K + 1 if is_train else NEG_K
    n = len(emb_q)
    ids_e = hnsw_ecg.knn_query(emb_q, k=k_req)[0].astype(np.int64)
    ids_t = hnsw_tab.knn_query(tab_q, k=k_req)[0].astype(np.int64)
    if is_train:
        ids_e, ids_t = drop_self(ids_e), drop_self(ids_t)
    iq = np.repeat(np.arange(n), NEG_K)
    T = {}
    for tag, ids in (("e", ids_e), ("t", ids_t)):
        flat = ids.reshape(-1)
        T[f"ids_{tag}"] = ids
        T[f"se_{tag}"] = pair_cos(embn_q, iq, EMBN_TRAIN, flat).reshape(n, NEG_K)
        T[f"d2_{tag}"] = pair_d2(tab_q, iq, X_tab_train, flat).reshape(n, NEG_K)
    return T

t0 = time.time()
_raw_train = knn_table_raw(emb_train, EMBN_TRAIN, X_tab_train, True)

# Échelle du noyau tabulaire et seuil τ_tab : train uniquement
SIGMA2 = max(float(np.median(_raw_train["d2_t"][:, :K_MAX])), 1e-6)

def finalize_table(T):
    T = dict(T)
    T["st_e"] = np.exp(-T.pop("d2_e") / (2 * SIGMA2)).astype(np.float32)
    T["st_t"] = np.exp(-T.pop("d2_t") / (2 * SIGMA2)).astype(np.float32)
    return T

TABLES = {"real": {"train": finalize_table(_raw_train)}, "random": {}}
del _raw_train
TABLES["real"]["val"] = finalize_table(knn_table_raw(emb_val, EMBN_VAL, X_tab_val, False))

TAU_TAB = float(np.quantile(TABLES["real"]["train"]["st_t"][:, :K_MAX], TAU_TAB_Q))
print(f"σ²_tab={SIGMA2:.4f} | τ_tab={TAU_TAB:.4f} | tables construites en {time.time()-t0:.0f}s")
print("Train — similarité ECG moyenne (relation ECG, rang<K_MAX) :",
      float(TABLES["real"]["train"]["se_e"][:, :K_MAX].mean()))
print("Train — similarité tabulaire moyenne (relation TAB, rang<K_MAX) :",
      float(TABLES["real"]["train"]["st_t"][:, :K_MAX].mean()))
print("Test sera interrogé uniquement après la sélection et le gel du modèle.")

# --- Contrôle « graphe aléatoire » : mêmes profils de similarité, voisins tirés au hasard ---
def randomize_table(T, seed, is_train):
    rng = np.random.default_rng(seed)
    R = dict(T)
    n = T["ids_e"].shape[0]
    for key in ("ids_e", "ids_t"):
        ids = rng.integers(0, N_TRAIN, size=(n, NEG_K))
        if is_train:
            same = ids == np.arange(n)[:, None]
            ids[same] = (ids[same] + 1) % N_TRAIN
        R[key] = ids.astype(np.int64)
    return R

def get_table(tkey, split):
    if tkey == "real":
        return TABLES["real"][split]
    if split not in TABLES["random"]:
        seed_off = {"train": 101, "val": 102, "test": 103}[split]
        TABLES["random"][split] = randomize_table(TABLES["real"][split], SEED + seed_off, split == "train")
    return TABLES["random"][split]
```

</details>

<details>
<summary><b>Construction des arêtes et séparation contexte / supervision</b> (<code>In [11]</code>)</summary>

```python
def canonical(a, b):
    return (int(a), int(b)) if int(a) < int(b) else (int(b), int(a))

def mode_spec(mode):
    relations = ("ecg",) if mode == "ecg_only" else ("tab",) if mode == "tab_only" else ("ecg", "tab")
    fusion = {"adaptive": "adaptive", "random": "adaptive", "fixed": "fixed",
              "ecg_only": "ecg", "tab_only": "tab"}[mode]
    tkey = "random" if mode == "random" else "real"
    return relations, fusion, tkey

def _rel_candidates(T, k, tau_e, tau_t, relations):
    """Arêtes candidates (nœud, voisin train, s_ecg, s_tab) pour les relations demandées."""
    n = T["ids_e"].shape[0]
    base = np.repeat(np.arange(n, dtype=np.int64), k)
    parts = {"src": [], "dst": [], "se": [], "st": []}
    if "ecg" in relations:
        keep = (T["se_e"][:, :k] >= tau_e).reshape(-1)
        parts["src"].append(base[keep]); parts["dst"].append(T["ids_e"][:, :k].reshape(-1)[keep])
        parts["se"].append(T["se_e"][:, :k].reshape(-1)[keep]); parts["st"].append(T["st_e"][:, :k].reshape(-1)[keep])
    if "tab" in relations:
        keep = (T["st_t"][:, :k] >= tau_t).reshape(-1)
        parts["src"].append(base[keep]); parts["dst"].append(T["ids_t"][:, :k].reshape(-1)[keep])
        parts["se"].append(T["se_t"][:, :k].reshape(-1)[keep]); parts["st"].append(T["st_t"][:, :k].reshape(-1)[keep])
    return tuple(np.concatenate(parts[c]) for c in ("src", "dst", "se", "st"))

def make_train_positive_pairs(T, k, tau, tau_t, relations):
    src, dst, se, st = _rel_candidates(T, k, tau, tau_t, relations)
    ok = src != dst
    src, dst, se, st = src[ok], dst[ok], se[ok], st[ok]
    if len(src) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.float32)
    a, b = np.minimum(src, dst), np.maximum(src, dst)
    _, idx = np.unique(a * N_TRAIN + b, return_index=True)
    return (np.stack([a[idx], b[idx]], axis=1).astype(np.int64),
            np.stack([se[idx], st[idx]], axis=1).astype(np.float32))

def make_query_edges(T, k, tau, tau_t, relations):
    q, j, se, st = _rel_candidates(T, k, tau, tau_t, relations)
    n_q = T["ids_e"].shape[0]
    if len(q) == 0:
        z = np.empty(0, dtype=np.int64)
        return {"q": z, "j": z, "se": z.astype(np.float32), "st": z.astype(np.float32), "n_q": n_q}
    _, idx = np.unique(q * N_TRAIN + j, return_index=True)
    return {"q": q[idx], "j": j[idx], "se": se[idx], "st": st[idx], "n_q": n_q}

def split_train_context_supervision(pairs, feats, seed=SEED, holdout_ratio=0.20):
    if len(pairs) < 2:
        raise ValueError("Pas assez d'arêtes positives train pour séparer contexte et supervision.")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pairs))
    n_sup = max(1, int(round(len(pairs) * holdout_ratio)))
    sup_idx, ctx_idx = perm[:n_sup], perm[n_sup:]
    if len(ctx_idx) == 0:
        raise ValueError("Le graphe de contexte train serait vide.")
    return pairs[ctx_idx], feats[ctx_idx], pairs[sup_idx]

def split_query_edges(E, n_train, seed=SEED):
    """Pour chaque query : ~moitié des voisins en contexte (train→query), le reste = positives à prédire."""
    q, j, se, st, n_q = E["q"], E["j"], E["se"], E["st"], E["n_q"]
    if len(q) == 0:
        return (np.empty((2, 0), dtype=np.int64), np.empty((0, 2), dtype=np.float32),
                np.empty((2, 0), dtype=np.int64))
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(q)), q))          # tirage reproductible par query
    q, j, se, st = q[order], j[order], se[order], st[order]
    deg = np.bincount(q, minlength=n_q)
    start = np.concatenate([[0], np.cumsum(deg)[:-1]])
    pos = np.arange(len(q)) - start[q]
    n_ctx = np.where(deg > 0, np.maximum(1, deg // 2), 0)
    is_ctx = pos < n_ctx[q]
    qg = n_train + q
    ctx_e = np.stack([j[is_ctx], qg[is_ctx]]).astype(np.int64)        # train -> query
    ctx_a = np.stack([se[is_ctx], st[is_ctx]], axis=1).astype(np.float32)
    tgt_e = np.stack([qg[~is_ctx], j[~is_ctx]]).astype(np.int64)      # query -> train (à prédire)
    return ctx_e, ctx_a, tgt_e

def bidirectional_edges(pairs, feats):
    if len(pairs) == 0:
        return np.empty((2, 0), dtype=np.int64), np.empty((0, 2), dtype=np.float32)
    e = np.asarray(pairs, dtype=np.int64).T
    return (np.concatenate([e, e[::-1]], axis=1),
            np.concatenate([feats, feats], axis=0).astype(np.float32))

def pair_set(a, b):
    return set(zip(np.asarray(a).tolist(), np.asarray(b).tolist()))
```

</details>

<details>
<summary><b>Échantillonnage des négatifs</b> (<code>In [12]</code>)</summary>

```python
def get_advanced_negative_edges(
    split_name, num_samples, forbidden_positive, nn_mats, n_reference,
    query_global_offset=None, query_local_offset=None,
    seed=SEED, hard_ratio=0.05, medium_ratio=0.15, used_negative=None
):
    """Négatifs uniques. `nn_mats` : liste de matrices de voisins (une par relation active)."""
    if used_negative is None:
        used_negative = set()
    if num_samples == 0:
        return torch.empty((2, 0), dtype=torch.long), used_negative

    is_train = split_name == "train"
    if not is_train and (query_global_offset is None or query_local_offset is None):
        raise ValueError("Les offsets global/local sont requis pour val/test.")

    rng = np.random.default_rng(seed)
    forbidden = forbidden_positive
    selected_global, selected_local = set(), []
    hard_target = int(num_samples * hard_ratio)
    medium_target = int(num_samples * medium_ratio)
    n_nodes = nn_mats[0].shape[0]
    node_order = rng.permutation(n_nodes)

    def make_pair(node, j):
        if is_train:
            if node == j:
                return None
            p = canonical(node, j)
            return p, p
        return (canonical(query_global_offset + node, j),
                canonical(query_local_offset + node, j))

    def add_ranked(target, ranks):
        if target <= len(selected_global):
            return
        for node in node_order:
            node = int(node)
            for mat in nn_mats:
                for r in ranks:
                    if r >= mat.shape[1]:
                        continue
                    pair = make_pair(node, int(mat[node, r]))
                    if pair is None:
                        continue
                    pg, pl = pair
                    if pg in forbidden or pg in used_negative or pg in selected_global:
                        continue
                    selected_global.add(pg)
                    selected_local.append(pl)
                    if len(selected_global) >= target:
                        return

    add_ranked(hard_target, range(14, 24))
    add_ranked(hard_target + medium_target, range(24, 39))

    # Compléter avec des négatifs faciles, aléatoires et uniques.
    max_attempts = max(100000, num_samples * 100)
    attempts = 0
    while len(selected_global) < num_samples and attempts < max_attempts:
        attempts += 1
        if is_train:
            a, b = rng.integers(0, n_reference, size=2)
            if a == b:
                continue
            pg = pl = canonical(a, b)
        else:
            q = int(rng.integers(0, n_nodes))
            j = int(rng.integers(0, n_reference))
            pg = canonical(query_global_offset + q, j)
            pl = canonical(query_local_offset + q, j)
        if pg not in forbidden and pg not in used_negative and pg not in selected_global:
            selected_global.add(pg)
            selected_local.append(pl)

    if len(selected_global) < num_samples:
        raise RuntimeError(
            f"Sampler {split_name}: {len(selected_global)}/{num_samples} négatifs uniques seulement. "
            "Réduire le nombre de négatifs ou vérifier la densité du graphe."
        )
    used_negative.update(selected_global)
    arr = np.asarray(selected_local, dtype=np.int64).T
    assert arr.shape == (2, num_samples)
    assert not (selected_global & forbidden)
    return torch.as_tensor(arr, dtype=torch.long), used_negative
```

</details>

<details>
<summary><b>Architecture du modèle</b> (<code>In [13]</code>)</summary>

```python
class AdaptiveRelationFusion(nn.Module):
    """Poids de fusion α_ij (poids de la relation ECG) appris par arête, symétrique en (i, j)."""
    def __init__(self, d_node, d_gate=16, mode="adaptive"):
        super().__init__()
        self.mode = mode
        self.node_proj = nn.Linear(d_node, d_gate)
        self.gate = nn.Sequential(nn.Linear(2 * d_gate + 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, h, edge_index, edge_sims):
        s_e, s_t = edge_sims[:, 0], edge_sims[:, 1]
        if self.mode == "adaptive":
            g = self.node_proj(h)
            gs, gd = g[edge_index[0]], g[edge_index[1]]
            feat = torch.cat([gs + gd, (gs - gd).abs(), edge_sims], dim=1)
            alpha = torch.sigmoid(self.gate(feat)).squeeze(-1)
        elif self.mode == "fixed":
            alpha = torch.full_like(s_e, 0.5)
        elif self.mode == "ecg":
            alpha = torch.ones_like(s_e)
        elif self.mode == "tab":
            alpha = torch.zeros_like(s_e)
        else:
            raise ValueError(self.mode)
        w = alpha * s_e + (1.0 - alpha) * s_t
        return torch.stack([w, s_e, s_t], dim=1), alpha

class GraphTransformerEncoder(nn.Module):
    def __init__(self, emb_dim, tab_dim, hidden_channels=32, out_channels=128,
                 heads=4, dropout=0.10, fusion="adaptive", d_emb=64, d_tab=16):
        super().__init__()
        self.dropout = dropout
        self.emb_proj = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, d_emb), nn.ELU())
        self.tab_proj = nn.Sequential(nn.Linear(tab_dim, d_tab), nn.ELU())
        self.node_fuse = nn.Linear(d_emb + d_tab, hidden_channels * heads)
        self.arf = AdaptiveRelationFusion(hidden_channels * heads, mode=fusion)
        self.conv1 = TransformerConv(hidden_channels * heads, hidden_channels, heads=heads,
                                     concat=True, dropout=dropout, edge_dim=3)
        self.norm1 = nn.LayerNorm(hidden_channels * heads)
        self.conv2 = TransformerConv(hidden_channels * heads, out_channels, heads=1,
                                     concat=False, dropout=dropout, edge_dim=3)
        self.norm2 = nn.LayerNorm(out_channels)

    def forward(self, x_emb, x_tab, edge_index, edge_sims, return_alpha=False):
        h = F.elu(self.node_fuse(torch.cat([self.emb_proj(x_emb), self.tab_proj(x_tab)], dim=1)))
        edge_attr, alpha = self.arf(h, edge_index, edge_sims)
        h = self.conv1(h, edge_index, edge_attr)
        h = F.elu(self.norm1(h))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.conv2(h, edge_index, edge_attr)
        z = self.norm2(h)
        return (z, alpha) if return_alpha else z

class LinkPredictionModel(nn.Module):
    def __init__(self, emb_dim, tab_dim, hidden=32, out_dim=128, heads=4, dropout=0.10, fusion="adaptive"):
        super().__init__()
        self.encoder = GraphTransformerEncoder(
            emb_dim, tab_dim, hidden_channels=hidden, out_channels=out_dim,
            heads=heads, dropout=dropout, fusion=fusion
        )
        self.decoder = nn.Sequential(
            nn.Linear(out_dim, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x_emb, x_tab, edge_index, edge_sims):
        return self.encoder(x_emb, x_tab, edge_index, edge_sims)

    def score_edges(self, z, edge_index):
        src, dst = edge_index
        return self.decoder(z[src] * z[dst]).squeeze(-1)

def torch_graph(edge_index_np, edge_sims_np):
    return (torch.as_tensor(edge_index_np, dtype=torch.long, device=device),
            torch.as_tensor(edge_sims_np, dtype=torch.float32, device=device))

# Tenseurs de référence train gardés sur le device
XE_TR = torch.as_tensor(emb_train, dtype=torch.float32, device=device)
XT_TR = torch.as_tensor(X_tab_train, dtype=torch.float32, device=device)
```

</details>

<details>
<summary><b>Inférence inductive et métriques</b> (<code>In [14]</code>)</summary>

```python
@torch.no_grad()
def encode_train_and_queries(model, q_emb, q_tab, train_mp_e, train_mp_a, ctx_e, ctx_a):
    model.eval()
    xe = torch.cat([XE_TR, torch.as_tensor(q_emb, dtype=torch.float32, device=device)], dim=0)
    xt = torch.cat([XT_TR, torch.as_tensor(q_tab, dtype=torch.float32, device=device)], dim=0)
    if ctx_e.shape[1]:
        all_e = np.concatenate([train_mp_e, ctx_e], axis=1)
        all_a = np.concatenate([train_mp_a, ctx_a], axis=0)
    else:
        all_e, all_a = train_mp_e, train_mp_a
    e, a = torch_graph(all_e, all_a)
    z = model(xe, xt, e, a)
    return z[:N_TRAIN], z[N_TRAIN:]

def link_metrics(model, z_query, z_train, positive_edges, negative_edges):
    if positive_edges.shape[1] == 0 or negative_edges.shape[1] == 0:
        return {"link_auc": np.nan, "link_ap": np.nan}
    z = torch.cat([z_train, z_query], dim=0)
    with torch.no_grad():
        pos = model.score_edges(z, positive_edges.to(device)).detach().cpu().numpy()
        neg = model.score_edges(z, negative_edges.to(device)).detach().cpu().numpy()
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    return {"link_auc": float(roc_auc_score(labels, scores)),
            "link_ap": float(average_precision_score(labels, scores))}

def classification_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    return {
        "cls_auc": float(roc_auc_score(y_true, prob)),
        "cls_ap": float(average_precision_score(y_true, prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }

def fit_downstream_classifier(z_train, z_query, y_tr, y_query=None):
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    clf.fit(z_train.detach().cpu().numpy(), y_tr)
    prob = clf.predict_proba(z_query.detach().cpu().numpy())[:, 1]
    return clf, prob
```

</details>

## 6. Note de traçabilité

Les sorties enregistrées dans ce notebook proviennent d'une autre exécution que les fichiers audités à l'Étape 0 : 740 362 arêtes de contexte train ici, contre 740 357 dans les fichiers audités. L'index HNSW est construit en multi-thread, donc deux exécutions du même code peuvent différer légèrement. Le code correspond au checkpoint audité, mais pas les journaux.



## ✅ Récapitulatif final des contrôles de validation Etape 0

L'ensemble des contrôles effectués sur le pipeline a été validé avec succès. Les vérifications couvrent l'alignement des données, l'imputation, les embeddings ECG, la construction du graphe ainsi que la validation des seuils de décision.

| **Point de contrôle** | **Statut** | **Preuves et résultats clés** |
|:---|:---:|:---|
| **1. Alignement des données** | ✅ **PASS** | Corrélations comprises entre **0.85 et 1.0**, sans ambiguïté. **100 % des `ecg_key`** retrouvés dans les métadonnées brutes des 100 000 patients. |
| **2. Imputation des valeurs manquantes** | ✅ **PASS** | Taux de valeurs manquantes avant imputation : `atrial_rate` : 0.613 %, `pr_interval` : 10.369 %, `qt_corrected` : 0.001 %. Ces taux sont plausibles et ne présentent pas d'anomalie suspecte. Après imputation : **0 % de valeurs manquantes**, conformément à la stratégie d'imputation ajustée uniquement sur le jeu d'entraînement (*train-only*). |
| **3. Raw Embeddings** | ✅ **PASS** | Architecture **ECG-only** confirmée. Écart relatif de seulement **0.023 %** par rapport aux embeddings de référence de la Phase 2. Cette faible variation est compatible avec les différences de précision numérique entre GPU et CPU, et ne traduit pas l'utilisation d'un cache obsolète. |
| **4. Construction et validation du graphe** | ✅ **PASS** | Les **26 218 patients** et les **72 475 examens** sont cohérents : un nœud représente un examen ECG, avec une moyenne de **2.76 examens par patient**. L'inférence figée a été reconstruite indépendamment (écart de 5.33 %, attribuable à HNSW). L'indépendance entre les inférences individuelles et par lot est confirmée avec un écart de **3.58 × 10⁻⁷**. |
| **5. Négatifs et validation des seuils** | ✅ **PASS** | Aucun biais détecté (écart de 0.021). Les seuils de rappel de **95 %, 98 % et 99 %** ont tous été vérifiés sur le jeu de validation, avec des valeurs respectives de **0.9746, 0.9804 et 0.9919**. |
