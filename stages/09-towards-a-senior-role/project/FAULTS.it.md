# I guasti

[English](FAULTS.md) · Italiano

Leggere prima questa pagina rovina l'esercizio. Torna qui quando `check.py` mantiene tutte le promesse, o dopo un'ora in cui non vai avanti.

<details>
<summary>Mostra i guasti</summary>

1. **I colori scambiati.** L'archivio è rosso-verde-blu, la telecamera dà blu-verde-rosso. Il canale 2, che nell'archivio è il blu dove si vede la crepa, dal vivo è il rosso dell'etichetta. In laboratorio tutto bene, sulla linea quasi ogni vasetto sembra crepato.
2. **Il vasetto tagliato.** `find_jar` calcola il bordo destro come "sinistra più 60", ma i vasetti sono larghi 90. Le crepe a destra non vengono mai guardate.
3. **Un pixel alla volta.** I cicli in Python impiegano molto più dei 40 millisecondi tra un vasetto e l'altro, quindi la coda cresce e ogni decisione arriva più tardi della precedente. Con operazioni sull'immagine intera bastano pochi millisecondi.
4. **Il disco nel posto sbagliato.** Salvare una foto richiede 150 millisecondi, e lo si fa prima di espellere. Il lavoro lento va in un altro thread, con una coda che può anche perdere qualcosa.
5. **Contare invece di leggere.** Il numero del vasetto arriva con la foto, ma il sistema conta da solo. Alla prima foto persa, tutti i numeri slittano di uno.
6. **L'errore che diventa un sì.** `except Exception: cracked = False`: se non trova il vasetto, lo dichiara buono. Chi non vede non può promuovere.
7. **La foto che non arriva.** Un salto nella numerazione vuol dire che un vasetto è passato senza che nessuno lo guardasse.
8. **La decisione tardiva.** L'orario della foto viene ignorato. Un colpo in ritardo butta un vasetto buono, quindi è meglio non darlo.
9. **La luce data per scontata.** Il cartoncino bianco è in ogni foto e nessuno lo legge. Serve sia a correggere il contrasto sia ad avvisare la sala di controllo.

</details>
