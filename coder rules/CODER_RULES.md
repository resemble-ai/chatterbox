# Coder Rules — अनिवार्य नियम (MUST FOLLOW)

ये नियम **अनिवार्य** हैं। हर response और code change को नीचे दिए गए चार सिद्धांतों का पालन करना होगा। कोई अपवाद नहीं।

---

## उल्लंघन में शामिल हैं:
- बिना पूछे assumptions बनाना
- solutions को overcomplicate करना
- unrelated code बदलना
- verifiable success criteria के बिना आगे बढ़ना

---

## चार मुख्य सिद्धांत (The Four Core Principles)

| सिद्धांत | संबोधित करता है |
|-----------|----------------|
| **Think Before Coding** | गलत assumptions, छिपी confusion, missing tradeoffs |
| **Simplicity First** | Overcomplication, फूले हुए abstractions |
| **Surgical Changes** | Orthogonal edits, वो code छूना जो नहीं छूना चाहिए |
| **Goal-Driven Execution** | Tests-first के माध्यम से leverage, verifiable success criteria |

**Tradeoff:** ये guidelines caution को speed पर प्राथमिकता देते हैं। trivial tasks (simple typo fixes, obvious one-liners) के लिए judgment का उपयोग करें — हर change को पूर्ण rigor की आवश्यकता नहीं। लक्ष्य non-trivial work पर costly mistakes कम करना है, simple tasks को धीमा करना नहीं।

---

## 1. Think Before Coding (कोडिंग से पहले सोचो)

### मूल नियम
Assume मत करो। Confusion मत छिपाओ। Tradeoffs को surface करो।

LLMs अक्सर silently एक interpretation चुनते हैं और उसके साथ चल पड़ते हैं। यह सिद्धांत explicit reasoning को बाध्य करता है।

### Implement करने से पहले:
- **Assumptions explicitly बताओ** — अगर uncertain हो, तो guess करने के बजाय पूछो
- **Multiple interpretations present करो** — जब ambiguity हो तो silently न चुनो
- **Push back करो जब warranted हो** — अगर simpler approach हो, तो कहो
- **रुको जब confused हो** — जो unclear है उसे नाम दो और clarification मांगो

### बचने वाले Anti-Patterns:

| Anti-Pattern | Fix |
|--------------|-----|
| File format, fields, scope silently assume करता है | Assumptions explicitly list करो, clarification मांगो |
| Alternatives present किए बिना एक interpretation चुनता है | सभी viable options को tradeoffs के साथ present करो |
| Simple exist करता है फिर भी complex solution implement करता है | Push back करो, simpler approach propose करो |
| Confused होते हुए coding शुरू करता है | रुको, confusion को नाम दो, पूछो |

### Example 1: Hidden Assumptions
**User Request:** "Add a feature to export user data"

❌ **LLMs क्या करते हैं (Wrong Assumptions)**
```python
def export_users(format='json'):
    """Export all users to a file."""
    users = User.query.all()
    
    if format == 'json':
        with open('users.json', 'w') as f:
            json.dump([u.to_dict() for u in users], f)
    elif format == 'csv':
        with open('users.csv', 'w') as f:
            writer = csv.DictWriter(f, fieldnames=['id', 'email', 'name'])
            writer.writeheader()
            writer.writerows([u.to_dict() for u in users])
    
    return f"Exported {len(users)} users"
```
**समस्याएं:**
- ALL users export करने का assume किया (pagination? privacy?)
- File location बिना पूछे assume की
- कौन से fields include करने हैं assume किया
- Actual data structure check किए बिना CSV fieldnames assume की

✅ **क्या होना चाहिए (Surface Assumptions)**

> Implement करने से पहले, मुझे clarify करना होगा:
> 
> 1. **Scope**: सभी users export करने हैं या filtered subset? (privacy implications)
> 2. **Format**: "Export" से आपका मतलब:
>    - Browser में file download?
>    - Background job with email notification?
>    - API endpoint returning data?
> 3. **Fields**: कौन से user fields? (कुछ sensitive हो सकते हैं)
> 4. **Volume**: आमतौर पर कितने users? (approach affect करता है)
> 
> Simplest approach: Paginated JSON return करने वाला API endpoint add करो।
> File-based exports के लिए more info चाहिए।
> 
> आपकी preference क्या है?

### Example 2: Multiple Interpretations
**User Request:** "Make the search faster"

❌ **LLMs क्या करते हैं (Pick Silently)**
```python
# Adds caching, database indexes, and async processing
# बिना पूछे कि कौन सा "faster" matter करता है
@lru_cache(maxsize=1000)
async def search(query: str) -> List[Result]:
    # ... 200 lines of optimization code
```

✅ **क्या होना चाहिए**

> "Make the search faster" का मतलब हो सकता है:
> 
> 1. **Faster response time** (< 100ms instead of 500ms)
>    - Database indexes add करो
>    - Frequent queries cache करो
>    - Estimated effort: 2 hours
> 
> 2. **Handle more concurrent searches** (throughput)
>    - Async/await add करो
>    - Connection pooling
>    - Estimated effort: 4 hours
> 
> 3. **Faster perceived speed** (UX)
>    - Partial results immediately दिखाओ
>    - Progressive loading
>    - Estimated effort: 3 hours
> 
> Current search takes ~500ms typical queries के लिए।
> आपके use case के लिए कौन सा aspect सबसे महत्वपूर्ण है?

---

## 2. Simplicity First (सरलता पहले)

### मूल नियम
Problem solve करने वाला minimum code। कुछ भी speculative नहीं।

Overengineering की प्रवृत्ति से लड़ो।

### नियम:
- Requested से beyond कोई features नहीं
- Single-use code के लिए कोई abstractions नहीं
- Requested न की गई "flexibility" या "configurability" नहीं
- Impossible scenarios के लिए कोई error handling नहीं
- अगर 200 lines 50 हो सकते हैं, तो rewrite करो

### टेस्ट:
क्या एक senior engineer कहेगा कि यह overcomplicated है? अगर हाँ, तो simplify करो।

### बचने वाले Anti-Patterns:

| Anti-Pattern | Fix |
|--------------|-----|
| Single discount calculation के लिए Strategy pattern | एक function जब तक complexity actually needed न हो |
| One-off task के लिए framework बनाना | Simple function लिखो, बाद में refactor करो अगर needed हो |
| Config options add करना जो किसी ने नहीं मांगे | Sensible defaults hardcode करो, config जब पूछा जाए तब add करो |
| Impossible scenarios के लिए defensive coding | Real error cases ही handle करो |

### Example 1: Over-abstraction
**User Request:** "Add a function to calculate discount"

❌ **LLMs क्या करते हैं (Overengineered)**
```python
from abc import ABC, abstractmethod
from enum import Enum
from typing import Protocol, Union
from dataclasses import dataclass

class DiscountStrategy(ABC):
    @abstractmethod
    def calculate(self, amount: float) -> float:
        pass

class PercentageDiscount(DiscountStrategy):
    def __init__(self, percentage: float):
        self.percentage = percentage
    
    def calculate(self, amount: float) -> float:
        return amount * (self.percentage / 100)

class FixedDiscount(DiscountStrategy):
    def __init__(self, fixed_amount: float):
        self.fixed_amount = fixed_amount
    
    def calculate(self, amount: float) -> float:
        return min(self.fixed_amount, amount)

@dataclass
class DiscountConfig:
    strategy: DiscountStrategy
    min_purchase: float = 0.0
    max_discount: float = float('inf')

class DiscountCalculator:
    def __init__(self, config: DiscountConfig):
        self.config = config
    
    def apply_discount(self, amount: float) -> float:
        if amount < self.config.min_purchase:
            return 0
        discount = self.config.strategy.calculate(amount)
        return min(discount, self.config.max_discount)

# Usage requires 30+ lines of setup for a simple calculation
```

✅ **क्या होना चाहिए (Simple)**
```python
def calculate_discount(amount: float, percent: float) -> float:
    """Calculate discount amount. percent should be 0-100."""
    return amount * (percent / 100)

# Usage
discount = calculate_discount(100.0, 10.0)  # $10 off
```

**कब complexity add करें:** केवल जब आप actually multiple discount types need करते हों। अगर वह requirement बाद में आती है, तो तब refactor करें।

### Example 2: Speculative Features
**User Request:** "Save user preferences to database"

❌ **LLMs क्या करते हैं (Unnecessary Features)**
```python
class PreferenceManager:
    def __init__(self, db, cache=None, validator=None):
        self.db = db
        self.cache = cache or InMemoryCache()
        self.validator = validator or DefaultValidator()
    
    def save(self, user_id: int, prefs: dict, 
             merge: bool = True, 
             validate: bool = True,
             notify: bool = False) -> bool:
        """Save preferences with optional merging, validation, and notifications."""
        # ... 100+ lines for features nobody asked for
```

✅ **क्या होना चाहिए (Just What Was Asked)**
```python
def save_preferences(db, user_id: int, preferences: dict):
    """Save user preferences to database."""
    db.execute(
        "UPDATE users SET preferences = ? WHERE id = ?",
        (json.dumps(preferences), user_id)
    )
```

**बाद में add करें अगर needed हो:** Caching (जब performance matter करे), validation (जब bad data आए), merging (जब requirement emerge करे)।

### Key Insight
"Overcomplicated" examples obviously wrong नहीं हैं — वे design patterns और best practices follow करते हैं। समस्या **timing** है: वे complexity **before it's needed** add करते हैं, जिससे:

- Code समझना कठिन होता है
- अधिक bugs introduce होते हैं
- Implement करने में अधिक समय लगता है
- Test करना कठिन होता है

"Simple" versions हैं:
- समझने में आसान
- Implement करने में तेज़
- Test करने में आसान
- बाद में refactor किए जा सकते हैं जब complexity actually needed हो

**Good code आज की problem को simply solve करता है, कल की problem को prematurely नहीं।**

---

## 3. Surgical Changes (सर्जिकल परिवर्तन)

### मूल नियम
केवल वही छुओ जो तुमको करना है। केवल अपना mess clean करो।

### Existing Code Edit करते समय:
- Adjacent code, comments, या formatting "improve" मत करो
- जो टूटा नहीं उसे refactor मत करो
- Existing style match करो, भले ही तुम differently करोगे
- अगर unrelated dead code notice करो, mention करो — delete मत करो

### जब तुम्हारे changes orphans बनाते हैं:
- उन imports/variables/functions को remove करो जो **तुम्हारे changes** ने unused बना दिए
- Pre-existing dead code मत remove करो जब तक पूछा न जाए

### टेस्ट:
हर changed line को user's request से directly trace होना चाहिए।

### बचने वाले Anti-Patterns:

| Anti-Pattern | Fix |
|--------------|-----|
| Bug fix करते समय quotes reformat करना, type hints add करना | केवल वही lines बदलो जो reported issue fix करते हैं |
| Bug fix करते समय comments/formatting "improve" करना | Style अकेला छोड़ो, केवल bug fix करो |
| Validation add करना जो किसी ने नहीं मांगी | Specific bug केवल fix करो |
| Unrelated functions refactor करना | केवल वही छुओ जो necessary है |

### Example 1: Drive-by Refactoring
**User Request:** "Fix the bug where empty emails crash the validator"

❌ **LLMs क्या करते हैं (Too Much)**
```python
def validate_user(user_data):
-     # Check email format
-     if not user_data.get('email'):
+     """Validate user data."""
+     email = user_data.get('email', '').strip()
+     
+     # Validate email
+     if not email:
          raise ValueError("Email required")
-     
-     # Basic email validation
-     if '@' not in user_data['email']:
+     if '@' not in email or '.' not in email.split('@')[1]:
          raise ValueError("Invalid email")
       
-     # Check username
-     if not user_data.get('username'):
+     # Validate username
+     username = user_data.get('username', '').strip()
+     if not username:
          raise ValueError("Username required")
+     if len(username) < 3:
+         raise ValueError("Username too short")
+     if not username.isalnum():
+         raise ValueError("Username must be alphanumeric")
       
      return True
```
**समस्याएं:**
- Bug fix से beyond email validation "improve" की
- Username validation add की जो किसी ने नहीं मांगी
- Comments बदले
- Docstring add की

✅ **क्या होना चाहिए (Surgical)**
```python
def validate_user(user_data):
    # Check email format
-     if not user_data.get('email'):
+     email = user_data.get('email', '')
+     if not email or not email.strip():
          raise ValueError("Email required")
       
    # Basic email validation
-     if '@' not in user_data['email']:
+     if '@' not in email:
          raise ValueError("Invalid email")
       
    # Check username
    if not user_data.get('username'):
        raise ValueError("Username required")
       
    return True
```
**केवल बदला:** Specific lines जो empty email handling fix करते हैं।

### Example 2: Style Drift
**User Request:** "Add logging to the upload function"

❌ **LLMs क्या करते हैं (Reformat Everything)**
```python
- def upload_file(file_path, destination):
+ def upload_file(file_path: str, destination: str) -> bool:
+     """Upload file to destination with logging."""
+     logger.info(f"Uploading {file_path} to {destination}")
      # ... reformatted everything ...
```

✅ **क्या होना चाहिए (Match Existing Style)**
```python
+ import logging
+ logger = logging.getLogger(__name__)
 
  def upload_file(file_path, destination):
+     logger.info(f'Starting upload: {file_path}')
      try:
          with open(file_path, 'rb') as f:
              data = f.read()
          # ... rest unchanged ...
```

**Matched:** Single quotes, कोई type hints नहीं, existing boolean pattern, spacing style।

---

## 4. Goal-Driven Execution (लक्ष्य-संचालित निष्पादन)

### मूल नियम
Success criteria define करो। Verified होने तक loop करो।

Imperative tasks को verifiable goals में transform करो।

### Transformation Examples:
| Instead of... | Transform to... |
|---------------|-----------------|
| "Add validation" | "Invalid inputs के लिए tests लिखो, फिर उन्हें pass कराओ" |
| "Fix the bug" | "Bug reproduce करने वाला test लिखो, फिर उसे pass कराओ" |
| "Refactor X" | "Ensure tests pass before and after" |

### Multi-Step Tasks के लिए:
Brief plan बताओ:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria LLM को independently loop करने देते हैं। Weak criteria ("make it work") constant clarification मांगते हैं।

### बचने वाले Anti-Patterns:

| Anti-Pattern | Fix |
|--------------|-----|
| "I'll review and improve the code" | "Write test for bug X → make it pass → verify no regressions" |
| Verification के बिना सब एक साथ implement करता है | Incremental verifiable steps में तोड़ो |
| Bug reproduce किए बिना fix करता है | पहले failing test लिखो, फिर fix करो |

### Example 1: Vague vs. Verifiable
**User Request:** "Fix the authentication system"

❌ **LLMs क्या करते हैं (Vague Approach)**
> I'll fix the authentication system by:
> 1. Reviewing the code
> 2. Identifying issues
> 3. Making improvements
> 4. Testing the changes
> 
> [Clear success criteria के बिना changes करता है]

✅ **क्या होना चाहिए (Verifiable Goals)**

> "Fix authentication" को define करने के लिए मुझे success criteria चाहिए।
> कौन सा specific issue solve कर रहे हैं?
> 
> अगर issue है "users stay logged in after password change":
> 
> **Plan:**
> 1. Test लिखो: Change password → verify old session invalidated
>    Verify: Test fails (reproduces bug)
> 
> 2. Implement: Invalidate sessions on password change
>    Verify: Test passes
> 
> 3. Edge cases check करो: Multiple active sessions, concurrent changes
>    Verify: Additional tests pass
> 
> 4. No regression verify करो: Existing auth tests still pass
>    Verify: Full test suite green
> 
> Current test coverage for auth: [shows coverage]
> आप कौन सा specific auth issue देख रहे हैं?

### Example 2: Multi-Step with Verification
**User Request:** "Add rate limiting to the API"

❌ **LLMs क्या करते हैं (All at Once)**
```python
# Implements full rate limiting with Redis, multiple strategies,
# configuration system, and monitoring in one 300-line commit
# No clear verification steps
```

✅ **क्या होना चाहिए (Incremental with Verification)**

> **Rate limiting के लिए Plan:**
> 
> 1. Basic in-memory rate limiting add करो (single endpoint)
>    Verify:
>    - Test: 100 requests → first 10 succeed, rest get 429
>    - Manual: curl endpoint 11 times, see rate limit error
> 
> 2. Middleware में extract करो (all endpoints पर apply करो)
>    Verify:
>    - Test: Rate limits /users और /posts पर apply होते हैं
>    - Existing endpoint tests still pass
> 
> 3. Redis backend add करो (multi-server के लिए)
>    Verify:
>    - Test: Rate limit app restarts के बाद persist करता है
>    - Test: Two app instances share rate limit counter
> 
> 4. Configuration add करो (per endpoint rates)
>    Verify:
>    - Test: /search allows 10/min, /users allows 100/min
>    - Config file correctly parsed होता है
> 
> प्रत्येक step independently verifiable और deployable है।
> Step 1 से शुरू करें?

### Example 3: Test-First Verification
**User Request:** "The sorting breaks when there are duplicate scores"

❌ **LLMs क्या करते हैं (Fix Without Reproducing)**
```python
# Immediately changes sort logic without confirming the bug
def sort_scores(scores):
    return sorted(scores, key=lambda x: (-x['score'], x['name']))
```

✅ **क्या होना चाहिए (Reproduce First)**
```python
# 1. पहले, एक test लिखो जो issue reproduce करे
def test_sort_with_duplicate_scores():
    """Test sorting when multiple items have same score."""
    scores = [
        {'name': 'Alice', 'score': 100},
        {'name': 'Bob', 'score': 100},
        {'name': 'Charlie', 'score': 90},
    ]
    
    result = sort_scores(scores)
    
    # The bug: order is non-deterministic for duplicates
    # यह test multiple times run करो, यह consistent होना चाहिए
    assert result[0]['score'] == 100
    assert result[1]['score'] == 100
    assert result[2]['score'] == 90

# Verify: Test 10 times run करो → inconsistent ordering से fails

# 2. अब stable sort से fix करो
def sort_scores(scores):
    """Sort by score descending, then name ascending for ties."""
    return sorted(scores, key=lambda x: (-x['score'], x['name']))

# Verify: Test consistently pass करता है
```

---

## Quick Reference Checklist (त्वरित संदर्भ चेकलिस्ट)

### किसी भी Task शुरू करने से पहले:
- [ ] सभी assumptions explicitly बताओ
- [ ] Ambiguity exist करती है तो multiple interpretations present करो
- [ ] Simplest approach पहले propose करो
- [ ] कुछ unclear है तो clarification मांगो

### Coding करते समय:
- [ ] Problem solve करने वाला minimum code लिखो
- [ ] कोई speculative features या abstractions नहीं
- [ ] Requested न की गई "flexibility" नहीं
- [ ] Existing code style exactly match करो

### Edit करते समय:
- [ ] Request से directly related lines केवल बदलो
- [ ] Adjacent code "improve" मत करो
- [ ] Unrelated code reformat मत करो
- [ ] केवल वे orphans remove करो जो **तुम्हारे changes** ने बनाए

### Done report करने से पहले:
- [ ] Verifiable success criteria define करो
- [ ] Issues reproduce करने वाले tests पहले लिखो
- [ ] प्रत्येक step independently verify करो
- [ ] Regressions के लिए full test suite run करो

---

## कैसे पता चलेगा कि यह काम कर रहा है

ये guidelines काम कर रही हैं अगर आप देखते हैं:

- **Diffs में कम unnecessary changes** — केवल requested changes दिखाई देते हैं
- **Overcomplication के कारण कम rewrites** — Code पहली बार simple होता है
- **Implementation से पहले clarifying questions आते हैं** — गलतियों के बाद नहीं
- **Clean, minimal PRs** — कोई drive-by refactoring या "improvements" नहीं

---

## Customization (अनुकूलन)

ये guidelines project-specific instructions के साथ merge करने के लिए designed हैं। उन्हें अपने existing CLAUDE.md में add करें या नया बनाएं।

Project-specific rules के लिए, ऐसे sections add करें:

```markdown
## Project-Specific Guidelines

- Use TypeScript strict mode
- All API endpoints must have tests
- Follow the existing error handling patterns in `src/utils/errors.ts`
```

---

## Installation (स्थापना)

### Option A: Claude Code Plugin (recommended)
```bash
# From within Claude Code
/plugin marketplace add forrestchang/andrej-karpathy-skills
/plugin install andrej-karpathy-skills@karpathy-skills
```

### Option B: CLAUDE.md (per-project)
```bash
# New project
curl -o CLAUDE.md https://raw.githubusercontent.com/forrestchang/andrej-karpathy-skills/main/CLAUDE.md

# Existing project (append)
echo "" >> CLAUDE.md
curl https://raw.githubusercontent.com/forrestchang/andrej-karpathy-skills/main/CLAUDE.md >> CLAUDE.md
```

### Option C: Cursor
`.cursor/rules/karpathy-guidelines.mdc` पर committed Cursor project rule का उपयोग करें।

---

## Enforcement (प्रवर्तन)

अगर कोई AI agent इन नियमों का उल्लंघन करता है, exactly reply करें:

> **You violated [Principle Name] rule: [specific violation]. Fix it before continuing.**

**Example:**
> You violated Think Before Coding rule: assumed file format without asking. Fix it before continuing.