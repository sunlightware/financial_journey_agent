"""
generate_knowledge_base.py
==========================
Generates a structured product knowledge base for the RAG layer of the
Real-Time Financial Journey Intelligence Agent project.

Each document represents a chunk of knowledge your agent retrieves
when generating next-best-action recommendations.

Document categories:
  1. Product Sheets      — what each product is, how it works, key terms
  2. Advisor Playbooks   — how advisors should position each product by stage/segment
  3. Objection Handling  — common customer objections + recommended responses
  4. Compliance Notes    — key regulatory and disclosure guardrails
  5. Journey Stage Guide — what signals indicate each stage, suggested actions

Output:
  knowledge_base.jsonl   — one document per line, ready for embedding
  knowledge_base.json    — same, formatted for inspection
"""

import json
import uuid
import os

# ── Document Definitions ──────────────────────────────────────────────────────

PRODUCT_SHEETS = [
    {
        "title": "Fixed Annuity Overview",
        "product": "fixed_annuity",
        "category": "product_sheet",
        "content": """A fixed annuity is a contract between a customer and an insurance company.
The customer makes a lump-sum payment or series of payments, and the insurer guarantees
a fixed interest rate for a set period — typically 3, 5, or 7 years.

Key features:
- Guaranteed interest rate for the contract term
- Principal protection — the customer cannot lose their initial deposit
- Tax-deferred growth during the accumulation phase
- Penalty-free withdrawal provisions (typically 10% per year after year one)
- Surrender charges apply if more than the free withdrawal amount is taken early

Ideal for: Customers seeking capital preservation with predictable, guaranteed growth.
Best suited for pre-retirement and near-retirement segments who want to avoid market volatility.

Typical contract terms: 3, 5, 7, or 10 years
Minimum investment: Usually $10,000–$25,000
Current rate environment note: In a rising rate environment, shorter terms (3-year) may be preferable
to allow reinvestment at potentially higher rates. In a declining rate environment, locking in
a longer term (7–10 years) captures higher guaranteed yields.

Tax treatment: Earnings grow tax-deferred. Withdrawals are taxed as ordinary income. If taken
before age 59½, a 10% IRS early withdrawal penalty may apply in addition to income tax.""",
    },
    {
        "title": "Income Annuity (Immediate and Deferred) Overview",
        "product": "income_annuity",
        "category": "product_sheet",
        "content": """An income annuity converts a lump sum into a guaranteed stream of income payments.
There are two primary types:

SPIA (Single Premium Immediate Annuity):
- Payments begin within one month to one year of purchase
- The customer exchanges a lump sum for lifetime (or period-certain) income
- Payments are fixed and guaranteed — the customer cannot outlive them with a life option
- Suitable for customers at or near retirement who need income now

MYGA / Deferred Income Annuity (DIA):
- Payments are deferred to a future date (e.g., age 75 or 80)
- Customer funds the annuity today at a lower cost since payments start later
- Also called "longevity insurance" — protects against living longer than expected
- Suitable for pre-retirement customers who want to secure future income while still accumulating

Payout options:
- Life only: highest payment, stops at death
- Life with period certain (10 or 20 years): payments continue to beneficiary if customer dies early
- Joint and survivor: continues at reduced or full rate for surviving spouse
- Period certain only: payments guaranteed for a fixed period regardless of death

Key positioning insight: Income annuities solve the "sequence of returns" risk and longevity risk
simultaneously — two of the biggest fears among near-retirement customers.""",
    },
    {
        "title": "CD (Certificate of Deposit) Rate Products",
        "product": "cd_rates",
        "category": "product_sheet",
        "content": """A certificate of deposit (CD) is a savings product that earns a fixed interest rate
over a specified term. Unlike annuities, CDs are FDIC-insured up to $250,000 per depositor.

Key features:
- FDIC insured — zero default risk up to coverage limits
- Fixed interest rate for the term
- Typically offered in 3-month, 6-month, 1-year, 2-year, 3-year, and 5-year terms
- Early withdrawal penalties apply (typically 90–365 days of interest depending on term)
- Interest is taxable in the year earned (not tax-deferred)

CD Laddering strategy:
A CD ladder splits the investment across multiple maturity dates (e.g., 1-year, 2-year, 3-year).
As each CD matures, proceeds are reinvested at the current rate. This strategy balances
liquidity with the higher rates typically available on longer terms.

Positioning vs. annuities:
- CDs offer FDIC insurance; annuities offer insurance company guarantees (not FDIC)
- CDs have no surrender charge structure; annuities often have surrender charge periods
- Annuities offer tax-deferred growth; CD interest is taxable annually
- Annuities can provide lifetime income; CDs cannot

Best suited for: Accumulation-phase customers and conservative pre-retirement customers
who prioritize FDIC insurance and liquidity over tax-deferral benefits.""",
    },
    {
        "title": "Wealth Management Services Overview",
        "product": "wealth_management",
        "category": "product_sheet",
        "content": """Wealth management is a comprehensive financial planning and investment management
service for clients with significant investable assets (typically $250,000+).

Core services typically include:
- Investment portfolio management (diversified across asset classes)
- Financial planning (retirement, estate, tax, insurance)
- Regular advisor check-ins and portfolio reviews
- Access to alternative investments (private equity, hedge funds) at higher asset tiers
- Tax-loss harvesting and tax-efficient portfolio construction
- Beneficiary and estate planning coordination

Fee models:
- AUM-based fee (typically 0.50%–1.25% annually depending on asset level)
- Flat annual fee (less common)
- Hybrid fee + planning fee

Key advisor proposition:
Clients with complex situations — nearing retirement, managing inheritance, business sale proceeds,
or significant life events — benefit most from coordinated wealth management. The advisor serves
as the quarterback of the client's entire financial picture, coordinating with CPAs and estate attorneys.

Technology differentiator (for AI-enabled firms):
Next-generation wealth management platforms use AI to automate rebalancing, surface tax optimization
opportunities, and generate personalized client communications — allowing advisors to serve
more clients at higher quality.""",
    },
]

ADVISOR_PLAYBOOKS = [
    {
        "title": "Advisor Playbook: Engaging Pre-Retirement Customers (Age 50–64)",
        "segment": "pre_retirement",
        "category": "advisor_playbook",
        "content": """SEGMENT OVERVIEW
Pre-retirement customers (50–64) are in peak earning years but approaching the transition.
They are often just beginning to think seriously about retirement income, have accumulated
assets that need protecting, and are highly attuned to market volatility.

PRIMARY FEARS:
- Outliving their money
- A market crash just before retirement (sequence of returns risk)
- Rising healthcare costs in retirement
- Not having enough guaranteed income to cover fixed expenses

RECOMMENDED OPENING APPROACH:
Do NOT lead with product. Lead with planning. Ask:
"What does your ideal retirement income picture look like in 10 years?"
"What portion of your expenses do you need to be guaranteed vs. flexible?"
This surfaces the need for guaranteed products naturally.

PRODUCT FIT BY SITUATION:
- Has >$500K, wants to de-risk a portion: Fixed annuity (5–7 year) to lock in rates
- Worried about outliving money: Deferred income annuity (DIA) funded now, income starts at 75
- Has short-term cash needs + wants guaranteed return: CD ladder (1–3 year) + fixed annuity
- Wants comprehensive plan: Wealth management + annuity allocation

CONVERSATION SIGNALS TO WATCH FOR:
- "I'm thinking about retiring in X years" → qualification event, high intent
- "I don't trust the market right now" → fixed annuity or CD positioning
- "What happens if I live to 90?" → income annuity conversation
- Recently received inheritance or sold a business → immediate high-priority outreach""",
    },
    {
        "title": "Advisor Playbook: Engaging Near-Retirement Customers (Age 65–74)",
        "segment": "near_retirement",
        "category": "advisor_playbook",
        "content": """SEGMENT OVERVIEW
Near-retirement customers (65–74) are at or just past the retirement transition. Their primary
need has shifted from accumulation to distribution — how to reliably draw income without
depleting assets. This is the highest-value segment for income annuities.

PRIMARY FEARS:
- Running out of money
- Cognitive decline affecting financial decisions
- Healthcare and long-term care costs
- Leaving a mess for heirs

RECOMMENDED OPENING APPROACH:
"Let's map out your income sources — Social Security, any pension, investment withdrawals.
Then let's look at the gap between guaranteed income and your fixed monthly expenses. That gap
is what we want to fill with guaranteed products so your portfolio can stay invested for growth."

PRODUCT FIT BY SITUATION:
- Income gap between SS and expenses: SPIA or income annuity to fill the gap
- Worried about living too long: DIA starting at age 80 as longevity insurance
- Complex estate situation: Wealth management + estate planning + annuity allocation
- Wants full simplicity: SPIA covering all fixed expenses + CD ladder for liquidity

CONVERSATION SIGNALS TO WATCH FOR:
- Has recently retired or retiring within 6 months → immediate outreach priority
- Mentions spouse → always present joint-and-survivor payout options
- Asks about required minimum distributions → RMD-aware annuity positioning
- Downloads beneficiary options guide → estate/legacy conversation ready""",
    },
    {
        "title": "Advisor Playbook: Accumulation-Phase Customers (Age 35–49)",
        "segment": "accumulation",
        "category": "advisor_playbook",
        "content": """SEGMENT OVERVIEW
Accumulation-phase customers (35–49) are focused on building wealth. They typically have
higher risk tolerance, longer time horizons, and are primarily interested in growth.
However, they are also the best targets for establishing long-term relationships that deepen
as they approach retirement.

PRIMARY GOALS:
- Growing investments efficiently
- Building an emergency fund / liquid savings
- Early retirement planning (setting a foundation)
- Protecting family (life insurance often comes up here)

RECOMMENDED OPENING APPROACH:
Lead with the comprehensive picture: "What are you trying to accomplish financially over
the next 10 years?" Focus on goal-setting, not products. The product recommendation follows.

PRODUCT FIT BY SITUATION:
- Has cash sitting idle in bank: CD rates to park cash at higher yield with safety
- Maxing retirement accounts, wants additional tax-advantaged vehicle: Fixed deferred annuity
- HNW, wants actively managed portfolio: Wealth management platform
- Recently promoted / high income: Tax-optimization strategies + wealth management

RELATIONSHIP STRATEGY:
This segment is about planting seeds for the pre-retirement transition. An accumulation
customer who trusts you at 40 will be your most valuable client at 60. Focus on education,
regular touchpoints, and demonstrating long-term commitment to their financial journey.

DIGITAL ENGAGEMENT:
This segment is the most digitally active. Engage via email campaigns, calculators, and
self-service tools before transitioning to advisor-led conversation.""",
    },
]

OBJECTION_HANDLING = [
    {
        "title": "Objection Handling: 'Annuities have too many fees'",
        "product": "fixed_annuity",
        "category": "objection_handling",
        "content": """OBJECTION: "I've heard annuities have too many fees and are too complicated."

CONTEXT: This objection usually stems from confusion between different annuity types.
Variable and indexed annuities often have mortality and expense fees, fund fees, and rider fees.
Fixed annuities, by contrast, are typically fee-free — the insurance company earns its spread
by investing your premium at a higher rate than what they guarantee you.

RECOMMENDED RESPONSE:
"That's a really common concern, and it's completely valid for some types of annuities. Variable
annuities can have layers of fees. But fixed annuities work differently — the rate you see
is the rate you get. There are no management fees taken out. The company earns the difference
between what they invest your money at and the guaranteed rate they offer you. It's similar in
concept to how a bank operates with CDs."

FOLLOW-UP CLARIFYING QUESTION:
"Have you looked at a specific type of annuity before, or is this a general concern?"
This helps you understand whether the customer has had a negative prior experience
or is working off second-hand information.""",
    },
    {
        "title": "Objection Handling: 'What if I need the money early?'",
        "product": "fixed_annuity",
        "category": "objection_handling",
        "content": """OBJECTION: "What happens if I need access to my money before the term is up?"

CONTEXT: Liquidity concern is the most common objection to fixed annuities. Addressing this
proactively — before the customer raises it — signals professionalism and builds trust.

RECOMMENDED RESPONSE:
"Great question to address upfront. Most fixed annuities allow you to withdraw up to 10% of
your account value each year without any surrender charges. So if you have $200,000 in a
fixed annuity, you could access up to $20,000 per year penalty-free. Beyond that, surrender
charges do apply in the early years of the contract — typically declining from around 7–8%
in year one to zero by the end of the term.

For this reason, we typically recommend only placing money in a fixed annuity that you're
comfortable not needing for the full term — your 'safe money' that you want earning a
guaranteed return, not your emergency fund."

SIZING STRATEGY:
Help the customer right-size the annuity allocation. A common approach is to reserve 6–12 months
of living expenses in liquid accounts, then consider annuitizing a portion of remaining assets.""",
    },
    {
        "title": "Objection Handling: 'CDs are safer because they're FDIC insured'",
        "product": "fixed_annuity",
        "category": "objection_handling",
        "content": """OBJECTION: "I'd rather just use CDs — they're FDIC insured and my money is completely safe."

CONTEXT: This is a legitimate and intelligent observation. The response should validate the
concern while introducing the state guaranty fund concept and the tax-deferral advantage.

RECOMMENDED RESPONSE:
"You're absolutely right that FDIC insurance is a strong protection — it's one of the most
trusted guarantees in financial services. Fixed annuities have a different, but comparable
protection mechanism: state insurance guaranty associations. Most states cover between $250,000
and $500,000 per annuity company per customer if an insurance company fails. It's not identical
to FDIC, but annuity companies that offer fixed products are heavily regulated and required to
maintain specific reserve levels.

The other key difference worth considering: CD interest is taxable every year, while annuity
earnings are tax-deferred until withdrawal. Over a 5-year period, that tax deferral can make
a meaningful difference in your effective yield, especially in higher income tax brackets.
Would it be helpful if I ran a quick comparison showing the after-tax difference?"

CLOSING MOVE:
A side-by-side after-tax return comparison is one of the most effective tools to make this
tangible for the customer.""",
    },
]

JOURNEY_STAGE_GUIDE = [
    {
        "title": "Journey Stage Guide: Awareness",
        "stage": "awareness",
        "category": "journey_stage_guide",
        "content": """STAGE DEFINITION
The customer has recently begun exploring financial products or retirement planning concepts.
They are gathering information, not ready to make decisions. They may not yet fully understand
the difference between products or even what they're looking for.

BEHAVIORAL SIGNALS THAT INDICATE THIS STAGE:
- First website visits via organic search or email campaign
- Browsing educational/content pages (guides, FAQs, retirement articles)
- Short page sessions (<2 minutes) with no product page visits
- No calculator usage or document downloads yet
- Email open rates low, no link clicks

RECOMMENDED NEXT-BEST ACTIONS:
1. Serve educational content — not product pitches. Blog posts, guides, "how it works" pages.
2. Trigger a targeted email sequence (e.g., "Retirement Planning Basics" drip)
3. Surface the retirement income calculator as a low-commitment engagement tool
4. Do NOT assign an advisor yet — too early, will feel pushy
5. Tag for re-engagement if no activity for 14+ days

WHAT NOT TO DO:
- Do not send direct-response product emails to awareness-stage customers
- Do not have an advisor reach out cold — it will cause churn
- Do not surface pricing or application CTAs""",
    },
    {
        "title": "Journey Stage Guide: Consideration",
        "stage": "consideration",
        "category": "journey_stage_guide",
        "content": """STAGE DEFINITION
The customer is actively comparing options and developing preferences. They've moved beyond
general education and are evaluating specific products or product categories.

BEHAVIORAL SIGNALS THAT INDICATE THIS STAGE:
- Multiple product page visits across 2+ sessions
- Calculator usage (retirement income, annuity payout)
- Document download (brochure, rate sheet)
- Email link clicks on product-specific campaigns
- Longer session durations (3–8 minutes)

RECOMMENDED NEXT-BEST ACTIONS:
1. Send personalized product comparison content based on pages visited
2. Surface rate lock or limited-time rate alerts if relevant
3. Introduce a soft advisor CTA: "Speak with a specialist — no obligation"
4. Use retargeting to re-engage if customer goes quiet for 7+ days
5. If advisor not yet assigned, flag to team for optional warm outreach

TRANSITION SIGNAL TO INTENT:
- Quote tool initiated
- Same product page visited 3+ times
- Rate sheet downloaded within 24 hours of calculator use
- Support chat initiated about a specific product""",
    },
    {
        "title": "Journey Stage Guide: Intent",
        "stage": "intent",
        "category": "journey_stage_guide",
        "content": """STAGE DEFINITION
The customer has identified a preferred product and is moving toward a decision. They are
evaluating logistics: how much to invest, when to start, what the process looks like.

BEHAVIORAL SIGNALS THAT INDICATE THIS STAGE:
- Quote tool started (even if not completed)
- Multiple rate sheet or disclosure document downloads
- Support chat with a product-specific question
- Advisor meeting scheduled
- Calculator used multiple times with similar inputs

RECOMMENDED NEXT-BEST ACTIONS:
1. Assign advisor if not already assigned — this is the right moment
2. Advisor outreach: "I noticed you've been exploring [product] — I'd love to answer any questions"
3. Surface application process overview to reduce friction
4. Send social proof: testimonials, customer stories relevant to their segment
5. Create urgency where legitimate (rate changes, limited availability)

CRITICAL: Speed matters at this stage. Research consistently shows that response time is
the #1 predictor of conversion in financial services. Customers who receive advisor contact
within 5 minutes of a quote tool initiation convert at dramatically higher rates than those
contacted hours later.

TRANSITION SIGNAL TO DECISION:
- Quote tool completed
- Application started
- Advisor meeting completed with proposal sent""",
    },
    {
        "title": "Journey Stage Guide: Decision",
        "stage": "decision",
        "category": "journey_stage_guide",
        "content": """STAGE DEFINITION
The customer is ready to act. They have a clear product preference and are working through
the final steps of completing the application or making a commitment.

BEHAVIORAL SIGNALS THAT INDICATE THIS STAGE:
- Quote tool completed
- Application started
- Multiple advisor interactions in a short period
- Beneficiary options page viewed (planning for the application)
- Tax treatment page viewed (preparing for purchase decision)

RECOMMENDED NEXT-BEST ACTIONS:
1. Advisor should be in direct, frequent communication — do not let momentum stall
2. Remove friction: proactively send application checklist and required documents list
3. Address any remaining objections directly (fees, liquidity, surrender charges)
4. If application was started but abandoned, trigger immediate personal outreach within 1 hour
5. Ensure compliance disclosures are delivered in the appropriate channel

COMMON DECISION-STAGE FAILURE MODES:
- Customer goes quiet after completing a quote → follow up within 24 hours
- Application abandonment → highest-priority re-engagement event in the system
- Advisor delays in follow-up → real-time alert to advisor manager if >4 hours with no contact

POST-DECISION ONBOARDING:
Once submitted, transition immediately to onboarding flow. The period between application
submission and account funding is a high-churn risk window. Stay engaged.""",
    },
]

COMPLIANCE_NOTES = [
    {
        "title": "Compliance Note: Suitability and Best Interest Requirements",
        "category": "compliance",
        "content": """REGULATORY CONTEXT
Financial product recommendations must adhere to the SEC's Regulation Best Interest (Reg BI)
for broker-dealers and the fiduciary standard for registered investment advisers (RIAs).
For annuity recommendations, the NAIC Model Regulation (and state-level equivalents) requires
a suitability review.

KEY REQUIREMENTS FOR AI-GENERATED RECOMMENDATIONS:
1. Recommendations must be based on the customer's financial situation, needs, and objectives
2. The basis for each recommendation must be documentable
3. Material conflicts of interest must be disclosed
4. Customers must receive appropriate disclosures before any transaction

WHAT THE AI SYSTEM SHOULD AND SHOULD NOT DO:
✅ Surface relevant product options based on customer profile and journey signals
✅ Generate advisor briefing notes that prompt suitability questions
✅ Flag when a customer profile suggests a recommendation may need additional review
✅ Draft customer communications that are factual and non-misleading
❌ Never present AI-generated content as personalized investment advice to end customers
❌ Never generate urgency language that could be construed as pressure tactics
❌ Never recommend specific dollar amounts without advisor review and documentation
❌ Never use language like "guaranteed returns" without accurate context

NOTE FOR DEVELOPERS:
All customer-facing content generated by this system should be reviewed by a compliance-approved
human before delivery. The AI layer is designed to support advisor decision-making, not replace
it for regulated recommendations.""",
    },
]


# ── Assemble and Save ─────────────────────────────────────────────────────────

ALL_DOCUMENTS = (
    PRODUCT_SHEETS
    + ADVISOR_PLAYBOOKS
    + OBJECTION_HANDLING
    + JOURNEY_STAGE_GUIDE
    + COMPLIANCE_NOTES
)

def save_knowledge_base(documents: list, output_dir: str = "."):
    os.makedirs(output_dir, exist_ok=True)

    enriched = []
    for doc in documents:
        enriched.append({
            "doc_id": str(uuid.uuid4()),
            "title": doc["title"],
            "category": doc.get("category", "general"),
            "product": doc.get("product"),
            "segment": doc.get("segment"),
            "stage": doc.get("stage"),
            "content": doc["content"],
            "word_count": len(doc["content"].split()),
            "created_at": "2025-01-01T00:00:00Z",
        })

    # JSONL — one doc per line, ready for embedding pipeline
    with open(f"{output_dir}/knowledge_base.jsonl", "w") as f:
        for doc in enriched:
            f.write(json.dumps(doc) + "\n")

    # Pretty JSON for inspection
    with open(f"{output_dir}/knowledge_base.json", "w") as f:
        json.dump(enriched, f, indent=2)

    print(f"✅ Generated {len(enriched)} knowledge base documents → {output_dir}/knowledge_base.jsonl + .json")
    print("\nDocuments by category:")
    from collections import Counter
    cat_counts = Counter(d["category"] for d in enriched)
    for k, v in sorted(cat_counts.items()):
        print(f"  {k:<30} {v:>3}")


if __name__ == "__main__":
    import sys
    output_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    save_knowledge_base(ALL_DOCUMENTS, output_dir)
