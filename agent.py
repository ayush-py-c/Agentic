
import os
from dotenv import load_dotenv
from typing import TypedDict, List

import chromadb
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# KNOWLEDGE BASE  (12 documents — one specific topic each)


DOCUMENTS = [
    {
        "id": "doc_001",
        "topic": "Non-Disclosure Agreement (NDA) — Key Clauses",
        "text": """A Non-Disclosure Agreement (NDA), also called a Confidentiality Agreement, is a legally
binding contract between two or more parties that establishes a confidential relationship. The party
or parties who sign the agreement commit to keeping sensitive information secret and not sharing it
with third parties without authorisation.

Key clauses found in a standard NDA include:
1. Definition of Confidential Information: Specifies exactly what information is protected — trade
   secrets, business plans, financial data, customer lists, technical specifications, etc.
2. Obligations of the Receiving Party: The party receiving information must not disclose it, must
   use it only for the agreed purpose, and must protect it with at least the same level of care
   they use for their own confidential data.
3. Exclusions from Confidentiality: Information already in the public domain, information the
   receiving party independently developed, or information received from a third party without
   restriction is typically excluded.
4. Duration: NDAs usually specify how long the confidentiality obligation lasts — commonly 2 to 5
   years, though trade secrets may be protected indefinitely.
5. Remedies for Breach: Because monetary damages are often hard to quantify, NDAs frequently
   include injunctive relief clauses — allowing a court to issue an injunction to stop ongoing
   disclosure. Liquidated damages clauses may also specify a pre-agreed penalty amount.
6. Return or Destruction of Information: On termination, the receiving party must return or
   destroy all confidential materials and certify in writing that this has been done.

Mutual NDAs bind both parties equally; unilateral NDAs bind only the receiving party. Always check
whether the NDA is mutual or one-way before signing."""
    },
    {
        "id": "doc_002",
        "topic": "Employment Contract — Essential Provisions",
        "text": """An employment contract is a formal agreement between an employer and an employee that
defines the terms and conditions of employment. Courts treat employment contracts as legally
binding documents, so every clause should be reviewed carefully before signing.

Essential provisions in an employment contract:
1. Job Title and Duties: Clearly defines the role, reporting structure, and whether duties can be
   changed by the employer unilaterally.
2. Compensation and Benefits: States the salary or hourly rate, bonus structure, commission plans,
   stock options, health insurance, provident fund contributions, and any other benefits.
3. Working Hours and Location: Sets standard hours, overtime expectations, remote-work rights, and
   the primary place of work. In India, Shops & Establishments Acts regulate maximum working hours.
4. Leave Entitlements: Specifies annual leave, sick leave, maternity/paternity leave, and public
   holidays in line with applicable labour law (e.g., Factories Act, Maternity Benefit Act).
5. Probationary Period: A typical probation period is 3–6 months, during which notice periods are
   shorter and performance standards are closely monitored.
6. Notice Period and Termination: Sets the minimum notice required by either party. Many Indian IT
   contracts include 90-day notice or "garden leave" provisions.
7. Non-Compete and Non-Solicitation: Restricts the employee from joining competitors or poaching
   clients/colleagues after leaving. Indian courts have generally held post-termination
   non-competes to be unenforceable as a restraint of trade unless narrowly drawn.
8. Intellectual Property Assignment: Any work created during employment is typically assigned to
   the employer. Check if this extends to personal projects created outside work hours.
9. Governing Law and Dispute Resolution: Specifies which state's law governs and whether disputes
   go to arbitration or civil courts."""
    },
    {
        "id": "doc_003",
        "topic": "Sale Deed — Property Transfer and Registration",
        "text": """A sale deed is the primary legal document that transfers ownership of immovable property
(land, building, or flat) from a seller (vendor) to a buyer (vendee). Under the Transfer of
Property Act, 1882 (India), a sale deed is compulsory for immovable property worth more than
Rs. 100 and must be registered under the Registration Act, 1908.

Key contents of a sale deed:
1. Parties: Full names, addresses, and identification details of both the seller and buyer.
2. Property Description: Survey/khasra number, area in square feet or square metres, boundaries
   (north, south, east, west), and reference to the title deed from which the seller's title is
   derived.
3. Consideration (Sale Price): The total agreed price, the amount already paid as advance or
   token money, and the balance payable at registration. Both parties must confirm the price is
   accurate — understating value to reduce stamp duty is a criminal offence.
4. Encumbrances: Seller's declaration that the property is free from mortgages, liens, litigation,
   or any other charge. An Encumbrance Certificate (EC) from the sub-registrar office should
   confirm this.
5. Title Warranty and Indemnity: Seller guarantees title and agrees to compensate buyer if a
   third party later challenges ownership.
6. Possession: Date and manner of handing over physical possession to the buyer.
7. Stamp Duty and Registration: The buyer pays stamp duty (varies by state — typically 5–7% in
   most Indian states) and registration fees (1%). Both parties must be present at the
   sub-registrar office with two witnesses.

A sale agreement (agreement to sell) is different — it records the intention to sell but does not
transfer title. Title transfers only on execution and registration of the sale deed."""
    },
    {
        "id": "doc_004",
        "topic": "Lease Agreement — Residential and Commercial",
        "text": """A lease agreement (also called a rent agreement or tenancy agreement) is a contract by which
a landlord (lessor) grants a tenant (lessee) the right to occupy and use a property for a defined
period in exchange for rent. In India, leases exceeding 11 months must be registered; most
landlords use 11-month agreements to avoid registration.

Important clauses in a lease agreement:
1. Parties and Property: Full details of landlord, tenant, and property address with a description
   of included fixtures (air conditioners, parking spaces, etc.).
2. Lease Term: Start and end date. A fixed-term lease automatically expires; a periodic lease
   continues month-to-month until terminated.
3. Rent and Escalation: Monthly rent amount, due date (typically the 1st or 5th), accepted payment
   methods, and annual rent escalation percentage (commonly 5–10%).
4. Security Deposit: In India, deposits range from 2 months' rent (Maharashtra) to 10 months'
   rent (Bengaluru). The landlord must return the deposit within 30 days of vacating, minus
   legitimate deductions for damages.
5. Permitted Use: Residential or commercial use only — sub-letting or running a business from a
   residential property requires explicit written permission.
6. Maintenance Responsibilities: Distinguishes between routine maintenance (tenant's
   responsibility) and structural repairs (landlord's responsibility).
7. Termination and Notice: Most agreements require 30–60 days' notice from either party. Early
   termination by the tenant may mean forfeiture of deposit.
8. Lock-in Period: Many commercial leases include a lock-in (e.g., 3 years) during which neither
   party can terminate without paying the remaining rent as penalty.
9. Dispute Resolution: Rent Control Acts (state-specific) provide a Rent Controller authority for
   disputes. Arbitration clauses are common in commercial leases."""
    },
    {
        "id": "doc_005",
        "topic": "Power of Attorney (PoA) — Types and Legal Effect",
        "text": """A Power of Attorney (PoA) is a legal document by which a person (the principal or donor)
authorises another person (the agent or attorney-in-fact) to act on their behalf in legal,
financial, or personal matters. The Powers of Attorney Act, 1882 governs PoAs in India.

Types of Power of Attorney:
1. General PoA (GPA): Grants broad authority to the agent to handle all affairs — banking,
   property, business, litigation. Revocable by the principal at any time while alive and
   mentally competent.
2. Special / Limited PoA (SPA): Restricted to a specific transaction or task — e.g., selling a
   particular property or completing a specific court matter. Expires once the task is complete.
3. Durable PoA: Remains valid even if the principal becomes mentally incapacitated. India does
   not yet have a dedicated Durable PoA statute; such clauses are included in the document but
   their enforceability varies.
4. Irrevocable PoA: Cannot be revoked for the duration specified. Courts scrutinise these closely
   — they are valid only when coupled with an interest (e.g., the agent is also a co-owner).

Key legal points:
- A PoA does not transfer ownership; it only authorises action on behalf of the principal.
- For property transactions, the PoA must be registered if the principal is executing it for an
  NRI or if the transaction requires registration.
- The PoA automatically terminates on the death of the principal.
- Supreme Court (Suraj Lamp & Industries Pvt. Ltd. v. State of Haryana, 2012) held that a PoA
  cannot be used as a substitute for a registered sale deed to transfer property title.
- The agent owes a fiduciary duty to the principal and cannot act in self-interest."""
    },
    {
        "id": "doc_006",
        "topic": "Service Agreement — IT and Consulting Contracts",
        "text": """A service agreement is a contract between a service provider and a client that defines the
scope of services to be delivered, payment terms, timelines, and liability. In IT and consulting
contexts, service agreements are among the most commonly negotiated commercial contracts.

Critical clauses in a service agreement:
1. Scope of Work (SoW): A detailed description of deliverables — features, modules, reports,
   or consulting outputs. Vague scope is the most common source of contract disputes.
2. Milestones and Delivery Schedule: Specific dates for each deliverable with acceptance criteria.
   What constitutes "acceptance" should be defined clearly — subjective standards create disputes.
3. Change Order Process: Mechanism for requesting and approving changes to scope, price, and
   timeline. Work done outside the original SoW without a signed change order creates ambiguity
   about payment obligation.
4. Payment Terms: Fixed price vs. time-and-materials vs. retainer. Invoice schedule, payment due
   dates (net 30/45/60), and interest on late payments.
5. Intellectual Property: Whether the IP in deliverables transfers to the client (work-for-hire)
   or is licensed. Background IP (tools and frameworks the provider already owned) is typically
   licensed, not transferred.
6. Confidentiality: The service agreement usually includes NDA provisions or references a separate
   NDA for any sensitive client data the provider accesses.
7. Warranties: Provider warrants that deliverables will conform to specifications for a defined
   warranty period (typically 90 days post-delivery).
8. Limitation of Liability: Caps the provider's total liability at the fees paid in the preceding
   12 months. Consequential and indirect damages are usually excluded.
9. Termination for Convenience: Either party can terminate with 30–60 days' notice; client pays
   for work completed to date.
10. Governing Law and Arbitration: Disputes submitted to arbitration under Indian Arbitration and
    Conciliation Act, 1996 for faster resolution than civil courts."""
    },
    {
        "id": "doc_007",
        "topic": "Shareholder Agreement — Rights, Obligations, and Exit",
        "text": """A Shareholder Agreement (SHA) is a private contract among the shareholders of a company
(and often the company itself) that governs their relationship, rights, and obligations. Unlike the
Articles of Association, the SHA is confidential and not filed with the Registrar of Companies.

Key provisions in a shareholder agreement:
1. Share Capital and Ownership: Records each shareholder's percentage stake and sets out the
   authorised share capital.
2. Board Composition and Voting: Number of directors each major shareholder can appoint
   (investor nominee rights), quorum requirements, and reserved matters requiring unanimous or
   supermajority consent (e.g., change of business, new share issuance, acquisition).
3. Drag-Along Rights: Majority shareholders can force minority shareholders to sell their shares
   at the same price and terms when a buyer wants 100% of the company.
4. Tag-Along Rights: Minority shareholders can join (tag along) a majority sale — ensuring they
   receive the same deal as the majority.
5. Right of First Refusal (ROFR): Before selling shares to a third party, the selling shareholder
   must first offer them to existing shareholders at the same price.
6. Anti-Dilution: Protects investors from dilution if new shares are issued at a lower valuation
   than their investment (full ratchet vs. weighted average methods).
7. Vesting Schedule: Founder shares typically vest over 4 years with a 1-year cliff — ensures
   founders stay invested in the company.
8. Dividend Policy: Whether profits are distributed or retained for growth.
9. Exit Mechanisms: IPO, strategic sale, or buy-back provisions with timelines (e.g., investor
   can demand exit after 5 years).
10. Dispute Resolution: SIAC or LCIA arbitration clauses are common in VC-funded Indian startups."""
    },
    {
        "id": "doc_008",
        "topic": "Loan Agreement — Terms, Security, and Default",
        "text": """A loan agreement is a legal contract in which a lender agrees to provide funds to a borrower,
and the borrower agrees to repay them with interest under defined conditions. Loan agreements can
be secured (backed by collateral) or unsecured.

Key terms in a loan agreement:
1. Principal Amount: The exact sum lent.
2. Interest Rate: Fixed or floating rate, expressed as annual percentage rate (APR). In India,
   the RBI regulates maximum rates for certain lenders; private party loans have no statutory cap
   but unreasonably high rates may be challenged in court.
3. Repayment Schedule: EMI structure, repayment dates, and total tenure. An amortisation table
   should accompany the agreement.
4. Security / Collateral: Assets pledged by the borrower — property (mortgage), shares (pledge),
   gold, or fixed deposit receipts. Describes lender's right to enforce the security on default.
5. Prepayment: Right to repay early and whether a prepayment penalty applies (typically 2–3%).
6. Events of Default: Failure to pay an EMI, breach of a representation or warranty, insolvency,
   or change of control triggers default. On default, the entire outstanding amount becomes
   immediately payable (acceleration clause).
7. Covenants: Financial covenants (maintain a minimum DSCR) and negative covenants (do not take
   additional debt without lender's consent).
8. Guarantee: A personal guarantee from founders or directors makes them personally liable if the
   borrowing entity defaults.
9. Governing Law: SARFAESI Act, 2002 allows secured creditors to enforce collateral without
   court intervention for loans above Rs. 1 lakh in default."""
    },
    {
        "id": "doc_009",
        "topic": "Partnership Deed — Formation, Profit Sharing, and Dissolution",
        "text": """A Partnership Deed is the foundational document of a partnership firm, governed by the
Indian Partnership Act, 1932. It records the terms agreed among partners for the operation and
management of the business.

Contents of a Partnership Deed:
1. Name and Address of the Firm: The firm name cannot use words like 'Crown', 'Imperial', or
   names suggesting government connection without permission.
2. Names and Addresses of Partners: Full details of each partner.
3. Nature of Business: The type of business the partnership will carry on. Partners acting outside
   this scope may not bind the firm.
4. Capital Contribution: Amount each partner contributes — may be in cash, property, or services.
5. Profit and Loss Sharing Ratio: The ratio in which profits (and losses) are shared. If not
   specified, the Act defaults to equal sharing.
6. Interest on Capital: Whether partners receive interest on their capital contributions (commonly
   6% p.a. under the Act, but the deed can vary this).
7. Partner's Remuneration / Salary: A working partner may draw a salary, subject to the maximum
   allowed under the Income Tax Act, 1961 (relevant for tax deductibility).
8. Authority and Duties of Partners: Which decisions require unanimous consent vs. majority.
9. Admission and Retirement: Procedure for admitting new partners or for a partner to retire,
   including settlement of accounts.
10. Dissolution: Circumstances that trigger dissolution — expiry of term, completion of purpose,
    death, insolvency, or mutual consent. On dissolution, assets are applied first to pay outside
    creditors, then partners' advances, then capital, and finally profits.

Registration of a partnership firm is optional in India, but an unregistered firm cannot sue a
third party to enforce a contract right."""
    },
    {
        "id": "doc_010",
        "topic": "Arbitration Clause — Drafting and Enforcement",
        "text": """An arbitration clause is a provision in a contract that requires the parties to resolve
disputes through arbitration rather than litigation in civil courts. In India, arbitration is
governed by the Arbitration and Conciliation Act, 1996 (amended in 2015, 2019, and 2021).

Key elements of a well-drafted arbitration clause:
1. Scope: Specifies which disputes are covered — 'all disputes arising out of or in connection
   with this contract' is the broadest formulation and is preferred to avoid arguments about
   whether a specific dispute falls within the clause.
2. Number of Arbitrators: One arbitrator (for smaller disputes) or a three-arbitrator tribunal
   (for high-value commercial matters). An even number should never be specified.
3. Appointing Authority: Names the institution (ICC, SIAC, DIAC, Indian Council of Arbitration)
   or the mechanism for appointment (each party appoints one, the two appoint the third).
4. Seat and Venue: The seat determines the supervising courts (e.g., seat in Delhi means Delhi
   High Court supervises). The venue is where hearings physically take place and need not be the
   same as the seat.
5. Governing Law: Specifies which country's substantive law applies to the dispute.
6. Language: Especially important for international contracts — specifies the language of
   proceedings and documents.
7. Confidentiality: Arbitration is private but not automatically confidential; an express
   confidentiality clause is needed.

Important points under Indian law:
- An arbitration agreement must be in writing (Section 7, Arbitration Act).
- Courts must refer parties to arbitration if a valid arbitration agreement exists (Section 8).
- Domestic awards must be enforced within 3 years of the award date.
- Foreign awards are enforced under the New York Convention (Part II of the Act)."""
    },
    {
        "id": "doc_011",
        "topic": "Intellectual Property Assignment Agreement",
        "text": """An Intellectual Property (IP) Assignment Agreement transfers the ownership of intellectual
property rights from one party (the assignor) to another (the assignee). Common in acquisitions,
employment endings, freelance work, and startup formation, IP assignment is distinct from a
licence — assignment permanently transfers ownership, while a licence grants usage rights without
transferring ownership.

Types of IP covered by assignment agreements:
1. Patents: Registered rights protecting inventions. An assignment of a patent in India must be
   in writing and registered with the Indian Patent Office (Patents Act, 1970, Section 68).
2. Copyrights: Protects original literary, artistic, musical, and software works. Copyright
   assignment must be in writing signed by the assignor (Copyright Act, 1957, Section 19).
3. Trademarks: Registered brand names, logos, and slogans. Assignment must be with or without
   the goodwill of the business; in India, it must be recorded with the Trade Marks Registry.
4. Trade Secrets and Confidential Information: Not registered — protected contractually.
   Assignment transfers ownership of the secret and the right to enforce it.
5. Software and Source Code: Treated as a literary work under the Copyright Act. Ensure the
   assignment covers both the copyright and any related patents.

Key clauses:
- Identification of IP: Schedules attached to the agreement list all IP being transferred with
  registration numbers where applicable.
- Consideration: The price paid for the IP. In India, inadequate consideration can be challenged.
- Representations and Warranties: Assignor warrants they own the IP free from encumbrances and
  have the right to assign it.
- Moral Rights: In India, authors retain moral rights (right of paternity and integrity) even
  after assignment; these cannot be waived contractually.
- Further Assurance: Assignor agrees to sign additional documents needed to complete registration
  of the assignment."""
    },
    {
        "id": "doc_012",
        "topic": "Breach of Contract — Remedies and Limitation Period",
        "text": """A breach of contract occurs when a party fails to perform its contractual obligations without
a lawful excuse. Under the Indian Contract Act, 1872, the aggrieved party has several remedies
available.

Types of breach:
1. Actual Breach: The party has failed to perform when performance was due.
2. Anticipatory Breach: Before the performance date, one party clearly indicates they will not
   perform — the other party can sue immediately without waiting for the due date.
3. Material Breach: Affects the entire purpose of the contract — entitles the innocent party to
   treat the contract as terminated and claim damages.
4. Minor / Partial Breach: Incomplete or slightly defective performance — innocent party can
   claim compensation but cannot terminate.

Remedies under the Indian Contract Act:
1. Compensatory Damages (Section 73): Damages that naturally arose from the breach, or that
   both parties knew were likely at contract formation. Speculative or remote damages are not
   awarded.
2. Liquidated Damages (Section 74): Pre-agreed damages clauses are enforceable in India, but
   courts may reduce the amount if it is out of all proportion to the actual loss.
3. Specific Performance: Available for unique goods or property where monetary compensation is
   inadequate — governed by the Specific Relief Act, 1963 (amended 2018 to make specific
   performance generally available except where compensation is adequate).
4. Injunction: Court order to restrain a party from doing (or to compel them to do) a specific act.
5. Rescission: Cancellation of the contract, putting both parties back in their original positions.
6. Quantum Meruit: Payment for work actually done even if the contract was not fully performed.

Limitation period: Under the Limitation Act, 1963, a suit for breach of contract must be filed
within 3 years from the date of breach (or the date the breach became known). Missing the
limitation period bars the claim entirely."""
    },
]


# STATE

class CapstoneState(TypedDict):
    question:       str
    messages:       List[dict]
    user_name:      str          
    route:          str          
    retrieved:      str
    sources:        List[str]
    tool_result:    str
    answer:         str
    faithfulness:   float
    eval_retries:   int


# MODEL  (lazy-initialised so the module can be imported without env vars)

_llm = None
_embedder = None
_collection = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    return _llm


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def _get_collection():
    global _collection
    if _collection is None:
        embedder = _get_embedder()
        client = chromadb.Client()
        try:
            client.delete_collection("legal_kb")
        except Exception:
            pass
        col = client.create_collection("legal_kb")
        texts = [d["text"] for d in DOCUMENTS]
        ids   = [d["id"]   for d in DOCUMENTS]
        embs  = embedder.encode(texts).tolist()
        col.add(
            documents=texts,
            embeddings=embs,
            ids=ids,
            metadatas=[{"topic": d["topic"]} for d in DOCUMENTS],
        )
        _collection = col
    return _collection


# NODE FUNCTIONS

def memory_node(state: CapstoneState) -> dict:
    """Append question to history, apply sliding window, extract user name."""
    msgs = state.get("messages", [])
    msgs = msgs + [{"role": "user", "content": state["question"]}]
    if len(msgs) > 6:
        msgs = msgs[-6:]

    user_name = state.get("user_name", "")
    q_lower = state["question"].lower()
    if "my name is" in q_lower:
        import re
        m = re.search(r"my name is ([a-zA-Z ]+)", q_lower)
        if m:
            user_name = m.group(1).strip().title()

    return {"messages": msgs, "user_name": user_name}


def router_node(state: CapstoneState) -> dict:
    """Route to retrieve / memory_only / tool."""
    question = state["question"]
    messages = state.get("messages", [])
    recent   = "; ".join(
        f"{m['role']}: {m['content'][:60]}" for m in messages[-3:-1]
    ) or "none"

    prompt = f"""You are a router for a Legal Document Assistant chatbot.

Available routes:
- retrieve: search the legal knowledge base (NDAs, employment contracts, sale deeds, leases,
  power of attorney, service agreements, shareholder agreements, loan agreements, partnership
  deeds, arbitration clauses, IP assignments, breach of contract)
- memory_only: answer from conversation history only (e.g. "what did you just say?",
  "can you repeat that?", "what is my name?")
- tool: use the web_search tool for questions about very recent case law, new legislation,
  current interest rates, or news events after 2024

Recent conversation: {recent}
Current question: {question}

Reply with ONLY one word: retrieve / memory_only / tool"""

    response = _get_llm().invoke(prompt)
    decision = response.content.strip().lower()

    if "memory" in decision:
        decision = "memory_only"
    elif "tool" in decision:
        decision = "tool"
    else:
        decision = "retrieve"

    return {"route": decision}


def retrieval_node(state: CapstoneState) -> dict:
    """Query ChromaDB for the top 3 relevant chunks."""
    embedder   = _get_embedder()
    collection = _get_collection()
    q_emb      = embedder.encode([state["question"]]).tolist()
    results    = collection.query(query_embeddings=q_emb, n_results=3)
    chunks     = results["documents"][0]
    topics     = [m["topic"] for m in results["metadatas"][0]]
    context    = "\n\n---\n\n".join(
        f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks))
    )
    return {"retrieved": context, "sources": topics}


def skip_retrieval_node(state: CapstoneState) -> dict:
    """Return empty context for memory-only queries."""
    return {"retrieved": "", "sources": []}


def tool_node(state: CapstoneState) -> dict:
    """Web search tool for recent legal news and case law not in the KB."""
    question = state["question"]
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(question + " law India", max_results=3))
        if results:
            tool_result = "\n\n".join(
                f"{r['title']}: {r['body'][:300]}" for r in results
            )
        else:
            tool_result = "No web search results found for this query."
    except ImportError:
        tool_result = (
            "Web search not available (duckduckgo_search not installed). "
            "Please refer to official legal databases like SCC Online or Manupatra "
            "for recent case law."
        )
    except Exception as e:
        tool_result = f"Search error: {str(e)}. Please consult an official legal source."

    return {"tool_result": tool_result}


def answer_node(state: CapstoneState) -> dict:
    """Generate the final answer using context + history."""
    question     = state["question"]
    retrieved    = state.get("retrieved", "")
    tool_result  = state.get("tool_result", "")
    messages     = state.get("messages", [])
    eval_retries = state.get("eval_retries", 0)
    user_name    = state.get("user_name", "")

    name_intro = f" The user's name is {user_name}." if user_name else ""

    context_parts = []
    if retrieved:
        context_parts.append(f"LEGAL KNOWLEDGE BASE:\n{retrieved}")
    if tool_result:
        context_parts.append(f"WEB SEARCH RESULT:\n{tool_result}")
    context = "\n\n".join(context_parts)

    if context:
        system_content = (
            f"You are a professional Legal Document Assistant helping paralegals and junior "
            f"lawyers understand contracts and legal documents.{name_intro}\n\n"
            "RULES:\n"
            "1. Answer ONLY from the information in the context provided below.\n"
            "2. If the answer is not in the context, say: "
            "'I don't have that information in my knowledge base. Please consult a qualified "
            "lawyer or refer to an official legal database.'\n"
            "3. Do NOT give legal advice — explain what documents say, not what the user "
            "should do in their specific situation.\n"
            "4. Cite the relevant clause or section when possible.\n"
            "5. Never fabricate case citations, statute sections, or fee amounts.\n\n"
            f"{context}"
        )
    else:
        system_content = (
            f"You are a helpful Legal Document Assistant.{name_intro} "
            "Answer based on the conversation history. "
            "Never fabricate legal information."
        )

    if eval_retries > 0:
        system_content += (
            "\n\nIMPORTANT: Your previous answer did not meet faithfulness standards. "
            "Answer ONLY using information explicitly stated in the context above. "
            "Do not add anything from your general training knowledge."
        )

    lc_msgs = [SystemMessage(content=system_content)]
    for msg in messages[:-1]:
        if msg["role"] == "user":
            lc_msgs.append(HumanMessage(content=msg["content"]))
        else:
            lc_msgs.append(AIMessage(content=msg["content"]))
    lc_msgs.append(HumanMessage(content=question))

    response = _get_llm().invoke(lc_msgs)
    return {"answer": response.content}


FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES       = 2


def eval_node(state: CapstoneState) -> dict:
    """Score faithfulness; gate below threshold for a retry."""
    answer  = state.get("answer", "")
    context = state.get("retrieved", "")[:500]
    retries = state.get("eval_retries", 0)

    if not context:
        return {"faithfulness": 1.0, "eval_retries": retries + 1}

    prompt = (
        "Rate faithfulness: does this answer use ONLY information from the context?\n"
        "Reply with ONLY a number between 0.0 and 1.0.\n"
        "1.0 = fully faithful. 0.5 = some hallucination. 0.0 = mostly hallucinated.\n\n"
        f"Context: {context}\nAnswer: {answer[:300]}"
    )
    result = _get_llm().invoke(prompt).content.strip()
    try:
        score = float(result.split()[0].replace(",", "."))
        score = max(0.0, min(1.0, score))
    except Exception:
        score = 0.5

    gate = "✅" if score >= FAITHFULNESS_THRESHOLD else "⚠️"
    print(f"  [eval] Faithfulness: {score:.2f} {gate}")
    return {"faithfulness": score, "eval_retries": retries + 1}


def save_node(state: CapstoneState) -> dict:
    """Persist the assistant's answer into message history."""
    msgs = state.get("messages", [])
    msgs = msgs + [{"role": "assistant", "content": state.get("answer", "")}]
    return {"messages": msgs}


# ROUTING FUNCTIONS

def route_decision(state: CapstoneState) -> str:
    route = state.get("route", "retrieve")
    if route == "memory_only":
        return "skip"
    elif route == "tool":
        return "tool"
    return "retrieve"


def eval_decision(state: CapstoneState) -> str:
    faith   = state.get("faithfulness", 1.0)
    retries = state.get("eval_retries", 0)
    if faith < FAITHFULNESS_THRESHOLD and retries <= MAX_EVAL_RETRIES:
        return "answer"   # retry
    return "save"


# GRAPH ASSEMBLY

def build_graph():
    graph = StateGraph(CapstoneState)

    graph.add_node("memory",   memory_node)
    graph.add_node("router",   router_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("skip",     skip_retrieval_node)
    graph.add_node("tool",     tool_node)
    graph.add_node("answer",   answer_node)
    graph.add_node("eval",     eval_node)
    graph.add_node("save",     save_node)

    graph.set_entry_point("memory")

    graph.add_edge("memory",   "router")
    graph.add_conditional_edges("router", route_decision,
                                {"retrieve": "retrieve", "skip": "skip", "tool": "tool"})
    graph.add_edge("retrieve", "answer")
    graph.add_edge("skip",     "answer")
    graph.add_edge("tool",     "answer")
    graph.add_edge("answer",   "eval")
    graph.add_conditional_edges("eval", eval_decision,
                                {"answer": "answer", "save": "save"})
    graph.add_edge("save", END)

    app = graph.compile(checkpointer=MemorySaver())
    print("✅ Graph compiled successfully")
    return app


# HELPER

def ask(question: str, thread_id: str = "default", app=None) -> dict:
    if app is None:
        app = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    result = app.invoke({"question": question}, config=config)
    return result


# QUICK SANITY CHECK

if __name__ == "__main__":
    app = build_graph()
    q = "What is the difference between a sale deed and an agreement to sell?"
    print(f"\nQ: {q}")
    r = ask(q, thread_id="test-001", app=app)
    print(f"A: {r['answer'][:500]}")
    print(f"Route: {r.get('route')} | Faithfulness: {r.get('faithfulness', 0):.2f}")
