[Computer Vision Engineer from scratch](../../../README.it.md) / [Verso un ruolo senior](../README.it.md)

# Progetto finale: una linea da salvare

[English](README.md) · Italiano &nbsp;|&nbsp; Circa 24 ore

Una fabbrica di marmellate usa una telecamera per trovare i vasetti crepati, 25 al secondo. Nella demo andava benissimo. Sulla linea no, e chi la dirige sta per spegnerla:

- un vasetto buono su cinque finisce nel cestino, e quelli crepati passano quasi tutti;
- dopo qualche secondo l'espulsore colpisce il vasetto sbagliato;
- una mattina il cavo della telecamera era allentato, le foto erano nere, e per due ore è passato tutto senza che nessuno se ne accorgesse;
- da un mese la lampada è sempre più debole, e il pannello di controllo dice che va tutto bene.

| File | Che cosa contiene |
|---|---|
| `system/vision.py` | Trovare il vasetto, dare un punteggio alla crepa, scegliere la soglia |
| `system/line.py` | Ricevere le foto, decidere, muovere l'espulsore |
| `system/world.py` | La telecamera, l'archivio delle foto e il disco, simulati. **Non si tocca** |
| `check.py` | Quattro turni in tempo reale, e le promesse. Dura circa due minuti |

Tra la foto e l'espulsore passano 250 millisecondi. Una decisione giusta dopo 251 colpisce il vasetto dietro.

## Parti dalle misure

```bash
cd stages/09-towards-a-senior-role/project
python check.py
```

Ogni riga è una promessa fatta a chi usa il sistema: quanto è stato misurato, e quanto era stato promesso. Molte dicono FAIL. Alla fine non deve dirlo nessuna.

I tempi dipendono dal tuo computer. Se è molto più lento di un normale portatile puoi allargare quelli in secondi, spiegando il perché nel tuo documento. Gli altri restano così.

## Che cosa fare

1. **Leggi, poi scommetti.** Prima di eseguire qualcosa, scrivi quali guasti vedi nel codice e che cosa dovrebbe provocare ognuno. Scoprirai quanto è allenato il tuo occhio.
2. **Misura.** Collega ogni FAIL a una causa. Se non ci riesci, aggiungi una misura tua: `check.py` vede solo quello che esce.
3. **Un guasto alla volta.** Per ognuno: la misura prima, la correzione più piccola, la misura dopo, un commit. Se cambi tutto insieme, non saprai mai che cosa serviva.
4. **Aggiungi un test per ogni guasto**, così non ritorna.
5. **Scrivi il documento**, partendo da [DESIGN.it.md](DESIGN.it.md). Due pagine, non di più.
6. **Difendilo.** Dallo a una persona del mestiere e fatti fare le domande qui sotto. Se non hai nessuno, registrati mentre rispondi ad alta voce.

## Le domande che ti faranno

- La fabbrica raddoppia la velocità del nastro. Che cosa si rompe per primo, e come fai a saperlo senza provare sulla linea?
- Quando il sistema non vede, butta il vasetto. Chi ha deciso così, e quanto costa in una giornata con la telecamera guasta?
- Arriva una marmellata nuova, verde. Che cosa controlli prima di farla passare?
- Al posto del tuo filtro qualcuno propone una rete neurale. Con quali misure decidete?

## Quando hai finito

[FAULTS.it.md](FAULTS.it.md) elenca i guasti uno per uno, e in `solution/` c'è una versione riparata, da provare con `python check.py --solution`. È una soluzione, non l'unica: se la tua è diversa e mantiene le promesse, spiega perché è migliore.

**Hai finito quando:**

- [ ] Tutte le promesse di check.py sono mantenute, tre volte di fila
- [ ] Per ogni guasto hai scritto come l'hai trovato, la misura prima e la misura dopo
- [ ] Un documento di due pagine spiega le scelte, le alternative scartate e quando non basteranno più
- [ ] Hai difeso il documento davanti a una persona del mestiere, e hai annotato che cosa ti ha fatto cambiare
