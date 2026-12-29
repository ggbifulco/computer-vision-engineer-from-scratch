[Computer Vision Engineer from scratch](../../../README.it.md) / [MLOps: far durare il sistema](../README.it.md)

# Le basi del cloud: permessi, reti, segreti e costi

Prima di mettere online qualcosa devi sapere chi può toccarlo, chi può raggiungerlo e quanto costa quando non lo usa nessuno. Costruisci in miniatura il controllo dei permessi, un firewall, i link a tempo e una bolletta con i prezzi veri.

[English](README.md) · Italiano &nbsp;|&nbsp; 130 min &nbsp;|&nbsp; [Codice](lesson.py) &nbsp;|&nbsp; [Apri in Colab](https://colab.research.google.com/github/ggbifulco/computer-vision-engineer-from-scratch/blob/main/stages/08-mlops-making-the-system-last/46-cloud-basics/lesson.ipynb) &nbsp;|&nbsp; [Leggila sul sito](https://futureintelligence.space/academy/paths/computer-vision-engineer/cloud-basics)

## A cosa serve

Marta vuole provare una cosa veloce sul cloud. Crea una chiave di accesso con tutti i permessi, la incolla nel codice e salva il progetto su GitHub, in una repository pubblica. Va a dormire.

Ci sono programmi che leggono GitHub di continuo, in cerca proprio di quello. La mattina dopo sul suo account ci sono decine di macchine con GPU, accese in paesi dove Marta non è mai stata. Lavorano per qualcun altro, e il conto arriva a lei.

Marta non ha sbagliato a programmare. Le mancavano quattro risposte, che nessun tutorial su Docker ti dà:

- **chi può fare che cosa?** Quella chiave poteva fare tutto, mentre a Marta serviva leggere un file;
- **chi può arrivarci?** Una cosa accesa sul cloud può essere raggiungibile da tutto il mondo, o da nessuno;
- **dove stanno le chiavi?** Di sicuro non nel codice;
- **quanto sto spendendo?** Il contatore gira anche mentre dormi.

In questa lezione rispondi a tutte e quattro, e costruisci in Python una versione in miniatura di ogni meccanismo. Useremo i nomi di **AWS**, il cloud di Amazon. Quelli di Azure e Google Cloud sono in una tabella: cambiano le parole, le idee restano.

Ti basta sapere che cosa sono un'API e un container, dalle lezioni precedenti. Non serve un account: tutto il codice gira sul tuo PC.

## Come funziona

### Computer di altri, in edifici di altri

Il **cloud** è un insieme di computer che appartengono a un'azienda e che tu affitti, spesso a secondi. Il tuo spazio al suo interno si chiama **account**: ha un proprietario, una fattura e un muro che lo separa dagli account degli altri clienti.

I computer stanno in edifici veri, organizzati su due livelli:

- una **regione** è un luogo, per esempio Francoforte, Dublino o Milano;
- una **zona di disponibilità** è un gruppo di edifici dentro quella regione, con corrente e rete proprie.

![Una regione, tre gruppi di edifici](figures/region.it.svg)

*Se la zona A resta senza corrente, l'app continua a lavorare nella B.*

La regione si sceglie per tre motivi: dove devono restare i dati, quanto è vicina ai clienti, quali servizi offre. Quelli AI non ci sono dappertutto.

Le zone servono a non cadere tutti insieme. Se una zona è ferma con probabilità $p$, e i guasti non dipendono l'uno dall'altro, la probabilità che lo siano due nello stesso momento è

$$
P(\text{ferme entrambe}) = p \cdot p = p^2
$$

Con $p = 0{,}001$ una zona è ferma circa 44 minuti al mese. Due insieme, meno di 3 secondi. Nella realtà va un po' peggio, perché alcuni guasti colpiscono tutta la regione, ma il guadagno resta enorme.

### Lo stesso servizio, tre nomi

Ogni cloud ha centinaia di servizi. Per un'app AI ne bastano pochi, e ognuno risponde a una domanda:

| La domanda | AWS | Azure | Google Cloud |
|---|---|---|---|
| Chi può fare che cosa? | IAM | Entra ID e Azure RBAC | IAM |
| Chi è questo programma? | ruolo IAM | managed identity | service account |
| Chi può arrivarci? | VPC | Virtual Network | VPC |
| Dove metto i file? | S3 | Blob Storage | Cloud Storage |
| Chi gestisce Postgres? | RDS | Azure Database | Cloud SQL |
| Dove stanno le password? | Secrets Manager | Key Vault | Secret Manager |
| Che cosa è successo? | CloudWatch | Azure Monitor | Cloud Logging |
| Quanto spendo? | Budgets | Cost Management | Cloud Billing |

C'è anche una divisione dei compiti, che AWS chiama *responsabilità condivisa*. Il cloud risponde di edifici, macchine e dischi. **Tu rispondi di come li configuri**: se lasci un archivio aperto a tutti, per il cloud sta funzionando benissimo.

### Il buttafuori con la lista

**IAM** (*Identity and Access Management*, gestione di identità e accessi) è il servizio che decide chi può fare che cosa. Ogni richiesta ad AWS passa da lui, senza eccezioni. Contiene tre tipi di oggetti:

- un **utente** è una persona, o una chiave che la rappresenta;
- un **ruolo** è un'identità che un programma indossa mentre lavora, come una divisa;
- una **policy** è l'elenco delle regole attaccato all'uno o all'altro.

Una regola è un pezzetto di JSON con tre voci:

| Voce | Che cosa dice | Esempio |
|---|---|---|
| `Effect` | permetti o vieta | `Allow` |
| `Action` | l'operazione | `s3:GetObject`, cioè leggere un file |
| `Resource` | su che cosa | `arn:aws:s3:::shop-docs/*` |

L'ultima è un **ARN**, l'indirizzo completo di una cosa dentro AWS. Questo vuol dire "tutti i file del contenitore `shop-docs`": l'asterisco sta per qualsiasi testo.

Per decidere, IAM segue sempre lo stesso ordine:

![Come AWS decide se farti passare](figures/decision.it.svg)

*Un divieto vince su tutto. Il silenzio vale no.*

In formula, chiamando $V$ l'insieme delle regole che vietano questa richiesta e $P$ quello delle regole che la permettono:

$$
\text{passa} \iff V = \varnothing \;\text{ e }\; P \neq \varnothing
$$

Il simbolo $\varnothing$ indica un insieme vuoto. Quindi: nessuno vieta, e almeno uno permette.

Il principio da seguire si chiama **privilegio minimo**: dai solo i permessi che servono a fare il lavoro. Non è sfiducia verso il tuo codice. È che un giorno qualcuno potrebbe ingannarlo, per esempio con una prompt injection, cioè un testo scritto apposta per fargli fare altro, e in quel momento potrà fare tutto ciò che può fare lui.

![Che cosa potrebbe fare un intruso al posto della nostra app](figures/radius.it.svg)

*Con tutte e tre le policy l'app funziona. È il motivo per cui l'errore non si nota.*

### Una chiave che scade da sola

Ci sono due modi di dimostrare chi sei. Una **chiave permanente** è una stringa che vale finché qualcuno non la annulla. Un **ruolo** invece riceve credenziali temporanee, che durano qualche ora e si rinnovano da sole.

![Quanto vale una chiave rubata?](figures/keys.it.svg)

*La chiave permanente vale finché non te ne accorgi. Quella temporanea scade comunque.*

Se le credenziali durano $T$ ore e vengono rubate in un momento qualsiasi, al ladro ne resta in media la metà:

$$
\text{tempo utile} \approx \frac{T}{2}
$$

Con $T = 6$ ore sono 3 ore. Con una chiave permanente sono i giorni, o i mesi, che passano prima che qualcuno se ne accorga. In più il ruolo non si può pubblicare per sbaglio, perché **nel codice non c'è scritto niente**.

### Chi può bussare

La tua rete privata nel cloud si chiama **VPC** (*Virtual Private Cloud*). È uno spazio di indirizzi che da fuori non si vede. La dividi in **subnet**, come un edificio in piani:

- una subnet **pubblica** ha una strada verso internet;
- una subnet **privata** no: da fuori non ci si arriva.

L'ampiezza si scrive con una barra, per esempio `10.0.1.0/24`. Un indirizzo è fatto di 32 bit, e il numero dopo la barra dice quanti sono fissi:

$$
\text{indirizzi} = 2^{32 - n} \qquad\text{con } n = 24: \quad 2^8 = 256
$$

A ogni pezzo si attacca poi un **security group**, cioè l'elenco di chi può bussare e a quale **porta**. La porta è un numero che distingue i servizi sulla stessa macchina: 443 per HTTPS, 5432 per Postgres.

![Dalla strada al database non c'è una via diretta](figures/network.it.svg)

*Ognuno accetta solo chi gli sta davanti.*

Il **balancer** (*load balancer*, bilanciatore di carico) è l'unico pezzo che tutti possono raggiungere. Riceve le richieste e le distribuisce tra le copie dell'API.

Resta un problema: come fa un pezzo in una subnet privata a *uscire*, per esempio per chiamare un servizio esterno? Si usa un **NAT gateway**, una porta che si apre solo dall'interno. Ricordati il nome: lo ritroverai nella bolletta.

### File, database e cassaforte

**I file** vanno in S3, un archivio di oggetti. Un **bucket** è un contenitore, e ogni file al suo interno ha un nome, come `invoices/anna.pdf`. Le cartelle non esistono: quella barra fa parte del nome. I bucket nuovi sono privati, e devono restarlo. Per far scaricare un file a un cliente gli dai un **link firmato**, che vale pochi minuti.

**Il database** conviene prenderlo gestito. Il cloud si occupa di aggiornamenti, backup e copia di riserva; a te restano tabelle, domande e permessi.

**Le password** stanno in un archivio di segreti. L'app le chiede quando le servono, e IAM decide se dargliele. C'è un vantaggio in più: si possono cambiare spesso, e in automatico. È la **rotazione**. A patto che l'app se ne accorga, come vedrai nel passo 5.

### Il contatore gira sempre

Una fattura del cloud è una somma di due parti:

$$
\text{conto} = \underbrace{\sum_i \text{prezzo}_i \cdot \text{ore}_i}_{\text{quello che è acceso}} + \underbrace{\sum_j \text{prezzo}_j \cdot \text{quantità}_j}_{\text{quello che usi}}
$$

Il simbolo $\sum$ significa "somma di tutte le voci". Di solito si pensa alla seconda parte: richieste, token, gigabyte. Le sorprese arrivano dalla prima, che si paga anche con zero utenti. Un mese ha circa 730 ore, quindi 5 centesimi l'ora diventano 36 dollari.

![Un mese senza nemmeno un utente](figures/bill.it.svg)

*Prezzi ufficiali di Francoforte, dicembre 2026, senza il modello e senza tasse.*

## Scriviamo il codice

Useremo solo la libreria standard di Python. L'esempio è l'assistente di un negozio di lampade, che risponde leggendo i documenti del negozio. Con un modello che prevede le vendite cambierebbero i nomi delle cartelle, non i meccanismi.

### Passo 1: il buttafuori

`fnmatchcase` confronta un testo con un modello che può contenere asterischi. `decide` cerca tutte le regole che riguardano la richiesta, poi applica l'ordine visto sopra.

```python
from fnmatch import fnmatchcase

def decide(rules, action, resource):
    """A 'no' wins over everything; then a 'yes' is needed; if nobody spoke, it is no."""
    effects = [r["Effect"] for r in rules
               if any(fnmatchcase(action, a) for a in r["Action"])
               and any(fnmatchcase(resource, x) for x in r["Resource"])]
    if "Deny" in effects: return "no, a rule forbids it"
    return "yes" if "Allow" in effects else "no, nobody allowed it"

minimal = [
    {"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": ["arn:aws:s3:::shop-docs/*"]},
    {"Effect": "Deny", "Action": ["s3:*"], "Resource": ["arn:aws:s3:::shop-docs/drafts/*"]},
    {"Effect": "Allow", "Action": ["bedrock:InvokeModel*"], "Resource": ["arn:aws:bedrock:*"]},
]
docs = "arn:aws:s3:::shop-docs"
for action, resource in [("s3:GetObject", f"{docs}/returns.md"),
                         ("s3:GetObject", f"{docs}/drafts/prices-2027.md"),
                         ("s3:DeleteObject", f"{docs}/returns.md")]:
    print(f"{action:16s} {resource[13:]:32s} {decide(minimal, action, resource)}")
```
```text
s3:GetObject     shop-docs/returns.md             yes
s3:GetObject     shop-docs/drafts/prices-2027.md  no, a rule forbids it
s3:DeleteObject  shop-docs/returns.md             no, nobody allowed it
```

Tre richieste, tre risposte diverse. La seconda è vietata in modo esplicito, anche se la prima regola permetterebbe l'intero bucket. La terza non è vietata da nessuno: semplicemente nessuno l'ha permessa, e basta questo.

La differenza conta quando qualcosa non funziona. Nel secondo caso devi togliere un divieto, nel terzo aggiungere un permesso.

### Passo 2: quanto danno può fare?

Mettiamo che un intruso prenda il controllo dell'app. Proviamo le stesse otto operazioni con tre policy diverse.

```python
operations = {                                   # what someone could try with our identity
    "read the documents": ("s3:GetObject", f"{docs}/returns.md"),
    "call the model": ("bedrock:InvokeModel", "arn:aws:bedrock:eu:model"),
    "read the payroll": ("s3:GetObject", "arn:aws:s3:::shop-payroll/december.csv"),
    "delete documents": ("s3:DeleteObject", f"{docs}/returns.md"),
    "delete backups": ("s3:DeleteBucket", "arn:aws:s3:::shop-backup"),
    "delete the database": ("rds:DeleteDBInstance", "arn:aws:rds:eu:db/shop"),
    "switch on GPUs": ("ec2:RunInstances", "arn:aws:ec2:eu:gpu"),
    "create a new user": ("iam:CreateUser", "arn:aws:iam:::user/intruder"),
}
needed = {"read the documents", "call the model"}     # the only two our app really uses
policies = {
    "everything": [{"Effect": "Allow", "Action": ["*"], "Resource": ["*"]}],
    "all of s3": [{"Effect": "Allow", "Action": ["s3:*", "bedrock:*"], "Resource": ["*"]}],
    "minimal": minimal,
}

def reach(rules): return {name for name, o in operations.items() if decide(rules, *o) == "yes"}

for name, rules in policies.items():
    can = reach(rules)
    print(f"{name:11s} the app works: {needed <= can}   more than it needs: {len(can - needed)}")
    if can - needed: print("   ", ", ".join(sorted(can - needed)))
```
```text
everything  the app works: True   more than it needs: 6
    create a new user, delete backups, delete documents, delete the database, read the payroll, switch on GPUs
all of s3   the app works: True   more than it needs: 3
    delete backups, delete documents, read the payroll
minimal     the app works: True   more than it needs: 0
```

La colonna `the app works` dice sempre `True`. È la trappola: con una policy troppo larga non vedi nessun errore, quindi nessuno torna a stringerla. `s3:*` sembra un permesso ragionevole, "solo i file", eppure comprende gli stipendi e i backup.

Il modo pratico di arrivare alla policy minima è partire da zero, leggere l'errore e aggiungere una riga alla volta.

### Passo 3: chi arriva fin dove

`doors` è l'elenco dei security group. Ogni pezzo dice chi accetta: un indirizzo, scritto con la barra, oppure il nome di un altro pezzo. `0.0.0.0/0` ha zero bit fissi, quindi significa "tutto internet".

```python
from ipaddress import ip_address, ip_network

for name, block in {"public": "10.0.0.0/24", "private": "10.0.1.0/24"}.items():
    size = ip_network(block).num_addresses       # AWS keeps 5 addresses in each subnet
    print(f"{name:8s}{block}: {size} addresses, {size - 5} for you")

doors = {                                        # who may knock, and on which port
    "balancer": [("0.0.0.0/0", 443)],
    "api": [("balancer", 8000)],
    "database": [("api", 5432)],
}

def opens(doors, visitor, target, port):
    """visitor: the name of one of our pieces, or an address on the internet."""
    for allowed, p in doors[target]:
        if p == port and allowed == visitor: return True
        if p == port and "/" in allowed and visitor[0].isdigit():
            if ip_address(visitor) in ip_network(allowed): return True
    return False

stranger = "203.0.113.7"
for visitor, target, port in [(stranger, "balancer", 443), (stranger, "api", 8000),
                              ("api", "database", 5432), (stranger, "database", 5432)]:
    print(f"{visitor:12s}-> {target:9s}{port:5d} {opens(doors, visitor, target, port)}")

doors["database"].append(("0.0.0.0/0", 5432))    # "just for five minutes, to try something"
print("open to the world:", [(name, port) for name, rules in doors.items()
                             for allowed, port in rules if allowed == "0.0.0.0/0"])
```
```text
public  10.0.0.0/24: 256 addresses, 251 for you
private 10.0.1.0/24: 256 addresses, 251 for you
203.0.113.7 -> balancer   443 True
203.0.113.7 -> api       8000 False
api         -> database  5432 True
203.0.113.7 -> database  5432 False
open to the world: [('balancer', 443), ('database', 5432)]
```

Un estraneo arriva al balancer e lì si ferma. Al database passa solo l'API.

Le ultime righe mostrano l'errore più comune: qualcuno apre il database "per cinque minuti", per collegarsi da casa, e poi se ne dimentica. Il controllo finale trova due porte aperte al mondo. La 443 del balancer è voluta, l'altra no. Vale la pena di farlo girare ogni giorno.

### Passo 4: un link che scade

Un cliente deve scaricare la sua fattura, ma il bucket è privato. Il server scrive nel link quando scade, e aggiunge una **firma**: un codice calcolato dal testo e da una chiave che conosce solo lui. `hmac` è la funzione standard per farlo.

```python
import hashlib, hmac

KEY = b"known only to our server"

def signature(path, expires):
    message = f"{path}|{expires}".encode()
    return hmac.new(KEY, message, hashlib.sha256).hexdigest()[:12]

def make_link(path, now, seconds):
    return f"{path}?expires={now + seconds}&signature={signature(path, now + seconds)}"

def open_link(link, now):
    path, query = link.split("?")
    values = dict(pair.split("=") for pair in query.split("&"))
    if not hmac.compare_digest(values["signature"], signature(path, values["expires"])):
        return "refused: the signature does not match"
    return f"here is {path}" if now < int(values["expires"]) else "refused: expired"

link = make_link("invoices/anna.pdf", now=1000, seconds=300)
print(link)
print("after 1 minute :", open_link(link, 1060))
print("after 6 minutes:", open_link(link, 1360))
print("another invoice:", open_link(link.replace("anna", "marco"), 1060))
print("longer expiry  :", open_link(link.replace("1300", "9999"), 1360))
```
```text
invoices/anna.pdf?expires=1300&signature=09c95d0a717d
after 1 minute : here is invoices/anna.pdf
after 6 minutes: refused: expired
another invoice: refused: the signature does not match
longer expiry  : refused: the signature does not match
```

Il cliente può leggere tutto quello che c'è nel link, compresa la scadenza. Se però cambia una lettera, la firma non torna più, e per calcolare quella giusta gli serve la chiave. Così Anna non può aprire la fattura di Marco, né allungarsi il tempo.

`compare_digest` confronta le due firme impiegando sempre lo stesso tempo. Un normale `==` si ferma alla prima lettera diversa, e misurando quel tempo si può indovinare la firma un pezzo alla volta.

Nota il limite: chi ha il link entra. Se Anna lo inoltra, per cinque minuti funziona anche per altri.

### Passo 5: la password che cambia

Al minuto 60 la password del database cambia. Contiamo per quanti minuti, in una giornata, l'app viene rifiutata.

```python
class Vault:
    """The password changes at minute 60; the old one still works for `overlap` minutes."""
    def __init__(self, overlap): self.overlap = overlap
    def read(self, minute): return "old" if minute < 60 else "new"
    def works(self, password, minute):
        return password == self.read(minute) or (password == "old" and minute < 60 + self.overlap)

def failures(overlap, reread_every):
    """Minutes, out of 24 hours, in which the app is refused by the database."""
    vault, password, failed = Vault(overlap), None, 0
    for minute in range(24 * 60):
        if minute == 0 or (reread_every and (minute - 7) % reread_every == 0):
            password = vault.read(minute)
        failed += not vault.works(password, minute)
    return failed

for name, overlap, every in [("read once at the start", 0, None),
                             ("read again every 15 minutes", 0, 15),
                             ("same, and two passwords valid", 30, 15)]:
    print(f"{name:30s} minutes with errors: {failures(overlap, every)}")
```
```text
read once at the start         minutes with errors: 1380
read again every 15 minutes    minutes with errors: 7
same, and two passwords valid  minutes with errors: 0
```

Leggere la password una volta sola è il modo più naturale di scrivere il codice, e costa 23 ore di guasto. Rileggerla ogni 15 minuti riduce tutto a 7 minuti. Se per un po' valgono entrambe le password, gli errori spariscono.

Quando non puoi avere due password valide c'è un'altra strada: se il database rifiuta, rileggi il segreto e riprova una volta.

### Passo 6: la bolletta di un mese vuoto

Una piccola app con mezza **vCPU** (una fetta di processore) e 1 GB di memoria, un balancer, un database piccolo con 20 GB di disco. I prezzi sono quelli del listino AWS per Francoforte, a dicembre 2026.

```python
HOURS = 730                                      # hours in an average month
PRICE = {"vcpu": 0.04656, "gb": 0.00511, "balancer": 0.027, "address": 0.005, "nat": 0.052,
         "database": 0.019, "disk": 0.137, "secret": 0.40}      # dollars, Frankfurt, December 2026

def standing_bill(copies=1, nat=0):
    """What a small app costs in a month in which nobody uses it."""
    return {
        "containers": HOURS * copies * (0.5 * PRICE["vcpu"] + 1 * PRICE["gb"]),
        "load balancer": HOURS * PRICE["balancer"],
        "public addresses": HOURS * PRICE["address"] * (2 + (nat or copies)),
        "database": HOURS * PRICE["database"] + 20 * PRICE["disk"],
        "secret": PRICE["secret"],
        "NAT gateways": HOURS * PRICE["nat"] * nat,
    }

for name, bill in (("simple", standing_bill()), ("with two NAT gateways", standing_bill(nat=2))):
    print(f"{name}: {sum(bill.values()):.0f} dollars a month")
    print("   ", ", ".join(f"{item} {cost:.1f}" for item, cost in bill.items() if cost))
```
```text
simple: 68 dollars a month
    containers 20.7, load balancer 19.7, public addresses 10.9, database 16.6, secret 0.4
with two NAT gateways: 148 dollars a month
    containers 20.7, load balancer 19.7, public addresses 14.6, database 16.6, secret 0.4, NAT gateways 75.9
```

Sono 68 dollari al mese senza aver servito nessuno. Il container, cioè la tua app, è meno di un terzo.

Poi c'è la seconda riga. Molte guide consigliano di mettere l'API in una subnet privata, con un NAT gateway in ogni zona. È un buon consiglio per la sicurezza, ma quasi nessuna dice che **più che raddoppia il conto** di un progetto piccolo. Ne vale la pena quando tratti dati delicati, o quando lo chiedono le regole della tua azienda.

### Passo 7: accorgersene in tempo

Un'app costa 3,50 dollari al giorno. Dal giorno 8 qualcuno dimentica accesa una macchina di prova da 8,50. Il budget è 150. Confrontiamo due allarmi: "hai già speso l'80%" e "di questo passo sforerai". Il secondo usa una proporzione:

$$
\text{previsione} = \frac{\text{speso finora}}{\text{giorni passati}} \cdot 30
$$

```python
def first_days(daily, budget, days=30):
    """First day of the 'you have spent 80%' alarm and of the 'you are going to exceed' one."""
    spent, by_spend, by_forecast = 0, None, None
    for day, cost in enumerate(daily, start=1):
        spent += cost
        if by_spend is None and spent >= 0.8 * budget: by_spend = day
        if by_forecast is None and day >= 5 and spent / day * days > budget: by_forecast = day
    return by_spend, by_forecast, spent

# from day 8 a test machine is left on: 8.50 dollars a day that nobody notices
daily = [3.50 if day < 8 else 3.50 + 8.50 for day in range(1, 31)]
by_spend, by_forecast, total = first_days(daily, budget=150)
print(f"end of the month without looking: {total:.0f} dollars, with a budget of 150")
print(f"alarm on 80% spent: day {by_spend}    alarm on the forecast: day {by_forecast}")
saved = sum(daily[:by_forecast]) + 3.50 * (30 - by_forecast)
print(f"switched off on day {by_forecast}: {saved:.0f} dollars at the end of the month")
```
```text
end of the month without looking: 300 dollars, with a budget of 150
alarm on 80% spent: day 15    alarm on the forecast: day 9
switched off on day 9: 122 dollars at the end of the month
```

![La stessa macchina dimenticata, due allarmi](figures/budget.it.svg)

*L'allarme sulla previsione guarda dove stai andando, non dove sei.*

La previsione avvisa il giorno 9, un giorno dopo l'errore. L'altro allarme aspetta il giorno 15. Spegnendo subito il mese costa 122 dollari invece di 300. Si impostano entrambi: la previsione scopre le perdite lente, la soglia sullo speso conferma quelle grosse.

Per eseguirlo: `python learn.py run 46`.

## In produzione

### La prima sera con un account vero

Prima di creare qualsiasi cosa, in quest'ordine:

1. **Proteggi il proprietario.** L'utente con cui hai aperto l'account si chiama *root* e può fare tutto. Attiva il secondo fattore, non creargli chiavi di accesso e poi non usarlo più.
2. **Imposta un budget**, con i due allarmi del passo 7.
3. **Scegli una regione** e resta lì. Le cose dimenticate in altre regioni non compaiono nella pagina che guardi di solito.
4. **Accedi dal terminale senza chiavi permanenti.**

A dicembre 2026 un account nuovo riceve 100 dollari di credito, e altri 100 completando alcune attività. Finiti i crediti, o i sei mesi del piano gratuito, si paga.

```bash
aws login                                 # opens the browser: temporary credentials (AWS CLI 2.32+)
aws configure set region eu-central-1     # Frankfurt
aws sts get-caller-identity               # who am I, in which account?
```

L'ultimo comando risponde alla domanda "con quale identità sto lavorando?". Lancialo prima di ogni operazione importante: il classico disastro è credere di essere nell'account di prova.

### Bucket, permessi e budget con Terraform

Terraform descrive in un file che cosa deve esistere, e lo crea al posto tuo. Confronta il file con ciò che esiste già e cambia solo la differenza. Dentro riconosci i pezzi di oggi:

```hcl
resource "aws_s3_bucket" "docs" {
  bucket = "example-shop-docs"                  # the name must be unique in the whole of AWS
}

resource "aws_s3_bucket_public_access_block" "docs" {
  bucket                  = aws_s3_bucket.docs.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

data "aws_iam_policy_document" "app" {
  statement {                                   # the first rule of step 1
    effect    = "Allow"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.docs.arn}/*"]
  }
}

resource "aws_budgets_budget" "month" {
  name         = "whole-account"
  budget_type  = "COST"
  limit_amount = "150"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"
  notification {                                # the alarm on the forecast, step 7
    notification_type          = "FORECASTED"
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    subscriber_email_addresses = ["you@example.com"]
  }
}
```

Attenzione ai tempi: **un budget normale si aggiorna fino a tre volte al giorno**. Se un programma impazzito chiama il modello mille volte al minuto, l'email arriva ore dopo. Per questo i limiti veri stanno nella tua app: numero massimo di copie, tetto per cliente, quota di token. Per Bedrock AWS offre anche budget dedicati all'AI, aggiornati in pochi minuti. Possono bloccare le chiamate, ma solo se li crei dall'account che gestisce un'organizzazione.

### Link firmati e segreti da Python

Con `boto3`, la libreria di AWS per Python, i passi 4 e 5 diventano:

```python
import json, time
import boto3

s3 = boto3.client("s3", region_name="eu-central-1")        # no keys: it uses the role
link = s3.generate_presigned_url(
    "get_object", Params={"Bucket": "example-shop-invoices", "Key": "anna.pdf"}, ExpiresIn=300)

secrets, cache = boto3.client("secretsmanager", region_name="eu-central-1"), {}

def secret(name, max_age=900):
    """Reads the secret again every 15 minutes, so that rotation does not catch us out."""
    value, when = cache.get(name, (None, 0))
    if time.time() - when > max_age:
        value = json.loads(secrets.get_secret_value(SecretId=name)["SecretString"])
        cache[name] = (value, time.time())
    return value
```

Un dettaglio che fa perdere pomeriggi: un link firmato non può vivere più a lungo delle credenziali che lo hanno creato. Se chiedi 7 giorni ma la tua identità è un ruolo, il link muore quando scade la sessione del ruolo.

### Che cosa guardare quando qualcosa non va

| Che cosa vedi | Di solito è |
|---|---|
| errore 403, `AccessDenied` | un permesso: leggi nel messaggio quale azione e quale risorsa |
| la connessione resta appesa fino al timeout | la rete: manca una regola nel security group o la strada per uscire |
| `ExpiredToken` | credenziali temporanee scadute: rifai il login |
| errore 429 o `ThrottlingException` | hai superato una quota |
| funziona sul PC ma non nel container | sul PC usi la **tua** identità, nel container quella del ruolo |

La prima e la seconda riga sono le più utili. **Un rifiuto immediato è un permesso, un silenzio lungo è la rete.**

I log restano in CloudWatch per sempre, se non dici altro, e si pagano. Imposta una scadenza, per esempio 30 giorni. E ricorda: nei log non devono finire né password né dati personali.

## Errori tipici

- **`"Action": "*"` per far funzionare la demo.** Funziona, e resterà lì per anni. Parti stretto e allarga leggendo gli errori.
- **Chiavi permanenti nel codice, o in un file `.env` finito su GitHub.** Usa ruoli. Se è già successo, annulla subito la chiave: cancellare il file non basta, resta nella cronologia.
- **Il database aperto a `0.0.0.0/0`.** Viene trovato in poche ore da programmi che provano indirizzi a caso.
- **Un bucket pubblico per comodità.** Un link firmato risolve lo stesso problema.
- **La password letta solo all'avvio.** Tutto bene fino alla prima rotazione, di solito di notte.
- **Una policy sul bucket e non sui file.** `shop-docs` e `shop-docs/*` sono due risorse diverse: elencare i file riguarda la prima, leggerli la seconda.
- **Credere che spento significhi gratis.** Dischi, indirizzi riservati e copie di backup continuano a costare anche senza la macchina.
- **Lavorare come root.** Un errore di battitura non incontra nessun divieto.

## Le parole da ricordare

| Termine | Significato |
|---|---|
| **Account** | Il tuo spazio nel cloud, con un proprietario e una fattura. |
| **Regione** | Il luogo in cui stanno i computer, per esempio Francoforte. |
| **Zona di disponibilità** | Un gruppo di edifici indipendente dentro una regione. |
| **IAM** | Il servizio che decide chi può fare che cosa. |
| **Policy** | Un elenco di regole che permettono o vietano operazioni. |
| **Ruolo** | L'identità di un programma, con credenziali che scadono da sole. |
| **ARN** | L'indirizzo completo di una risorsa in AWS. |
| **Privilegio minimo** | Dare solo i permessi che servono. |
| **VPC e subnet** | La tua rete privata, e le parti in cui la dividi. |
| **Security group** | L'elenco di chi può connettersi, e a quale porta. |
| **NAT gateway** | L'uscita verso internet per chi sta in una subnet privata. |
| **Bucket** | Un contenitore di file in S3. |
| **Link firmato** | Un indirizzo che apre un file privato per poco tempo. |
| **Rotazione** | Cambiare una password a intervalli regolari, in automatico. |

## Esercizio: Permessi, porte, link e allarmi

Quattro controlli che il cloud fa per te, e che ora scrivi tu.

- **`decide`** applica le regole di IAM. Un divieto vince sempre, e se nessuno ha permesso la richiesta la risposta è no. *Suggerimento: raccogli gli effetti di tutte le regole che combaciano, poi guarda che cosa c'è dentro.*
- **`reachable`** trova tutti i pezzi a cui si arriva partendo da un punto, passo dopo passo. *Suggerimento: tieni un elenco di pezzi da visitare e un insieme di quelli già visti, altrimenti un giro chiuso non finisce mai.*
- **`open_link`** controlla un link firmato. Guarda prima la firma e solo dopo la scadenza, con `hmac.compare_digest`.
- **`first_alarm`** dice in quale giorno la previsione del mese supera il budget. Nei primi giorni non si pronuncia.

Completa [`exercise.py`](exercise.py), poi lancia questo comando dalla cartella principale della repo:

```bash
python learn.py check 46
```

Se ti blocchi, leggi [`test_exercise.py`](test_exercise.py): dai test si capisce che cosa deve fare ogni funzione. Quando hai finito, confronta il tuo codice con [`solution.py`](solution.py).

## Tocca a te

1. **Riscaldamento.** Quanti indirizzi ha una subnet `/26`, e quanti ne puoi usare su AWS? Quanto costa in un mese un servizio da 0,012 dollari l'ora, presente in due zone? *Suggerimento: 2 elevato a quanti bit restano liberi, e 730 ore.*
2. **Il permesso mancante.** Scrivi `explain(rules, action, resource)`, che oltre alla risposta restituisce la regola che ha deciso. Se nessuna regola ha permesso la richiesta, proponi quella da aggiungere, la più stretta possibile.
3. **Fin dove arriva.** L'intruso ora controlla l'API. Usando `doors`, scrivi una funzione che elenca tutti i pezzi raggiungibili da un punto di partenza, passo dopo passo. Poi aggiungi una macchina di prova che accetta tutti sulla porta 22 e che il database accetta: che cosa cambia? *Suggerimento: è una visita di un grafo, tieni da parte i pezzi già visti.*
4. **La tua bolletta.** Con i prezzi del passo 6 calcola il costo fisso del progetto che vuoi mettere online. Poi togli una voce alla volta e scrivi che cosa perdi.

**Hai finito quando** sai dire, per la tua app: quali permessi le servono, chi può raggiungere ogni pezzo, dove stanno le password e quanto costa un mese senza utenti.

## Mettiti alla prova

**1. Una regola permette di leggere tutto il bucket, un'altra vieta la cartella `drafts`. Puoi leggere un file in `drafts`?**

- **A.** Sì, perché almeno una regola lo permette
- **B.** No, un divieto vince sempre
- **C.** Dipende da quale regola è stata scritta prima

<details>
<summary>Risposta</summary>

**B.** L'ordine non conta. Se una sola regola vieta, la risposta è no.

</details>

**2. La tua API gira su AWS e deve leggere un file. Come le dai il permesso?**

- **A.** Le assegni un ruolo
- **B.** Metti una chiave di accesso nel codice
- **C.** Rendi pubblico il file

<details>
<summary>Risposta</summary>

**A.** Con un ruolo le credenziali arrivano da sole, durano poche ore e non le scrivi da nessuna parte.

</details>

**3. Quale regola è quasi sempre un errore?**

- **A.** Il balancer accetta tutti sulla porta 443
- **B.** L'API accetta solo il balancer sulla 8000
- **C.** Il database accetta tutti sulla 5432

<details>
<summary>Risposta</summary>

**C.** Al database deve arrivare solo chi ne ha bisogno, cioè l'API.

</details>

**4. La password del database cambia ogni settimana e l'app la legge solo all'avvio. Che cosa succede?**

- **A.** Niente, il cloud avvisa l'app
- **B.** Funziona fino al cambio, poi il database la rifiuta
- **C.** La password vecchia vale per sempre

<details>
<summary>Risposta</summary>

**B.** Va riletta di tanto in tanto, oppure dopo un rifiuto.

</details>

**5. La tua app non ha ancora utenti. Quanto spendi?**

- **A.** Zero, si paga solo quello che si usa
- **B.** Solo il costo del modello
- **C.** Il prezzo di tutto ciò che è acceso, come database e balancer

<details>
<summary>Risposta</summary>

**C.** Molti pezzi si pagano a ore, anche se nessuno li tocca.

</details>

## Per approfondire

- [AWS: Policy evaluation logic](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html)
- [AWS: Security best practices in IAM](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html)
- [AWS: Security groups](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html)
- [AWS: Sharing objects with presigned URLs](https://docs.aws.amazon.com/AmazonS3/latest/userguide/using-presigned-url.html)
- [AWS: Managing your costs with AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html)

---

[← 45. CI/CD per il machine learning: rilasciare senza paura](../45-ci-cd-ml/README.it.md) &nbsp;·&nbsp; [47. Drift: accorgersi che il mondo è cambiato →](../47-drift-monitoring/README.it.md)
