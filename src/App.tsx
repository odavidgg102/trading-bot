import { useMemo, useState } from 'react';
import { Upload } from 'lucide-react';
import { Header } from './components/Header';
import { ImportModal } from './components/ImportModal';
import { OverviewTab } from './components/OverviewTab';
import { PositionsTab } from './components/PositionsTab';
import { ScannerTelegramTab } from './components/ScannerTelegramTab';
import { TaxLedgerTab } from './components/TaxLedgerTab';
import {
  formatAccountLabel,
  getAccountKey,
  normalizePortfolioState,
  type DashboardTab,
  type PortfolioState,
} from './types/portfolio';

const STORAGE_ACCOUNTS_KEY = 'breakout_ledger_accounts_v2';
const LEGACY_DAILY_KEY = 'breakout_ledger_daily_v1';
const LEGACY_WEEKLY_KEY = 'breakout_ledger_weekly_v1';

interface StoredAccounts {
  accounts: Record<string, PortfolioState>;
  isCustom: boolean;
}

function tryNormalizeState(raw: unknown): PortfolioState | null {
  try {
    return normalizePortfolioState(raw);
  } catch {
    return null;
  }
}

function loadStoredAccounts(): StoredAccounts {
  try {
    const raw = localStorage.getItem(STORAGE_ACCOUNTS_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Record<string, unknown>;
      const clean: Record<string, PortfolioState> = {};
      for (const [k, v] of Object.entries(parsed)) {
        const normalized = tryNormalizeState(v);
        if (normalized) {
          clean[k] = normalized;
        }
      }
      if (Object.keys(clean).length > 0) {
        return { accounts: clean, isCustom: true };
      }
    }

    // Migrate legacy v1 keys if present
    const migrated: Record<string, PortfolioState> = {};
    for (const key of [LEGACY_DAILY_KEY, LEGACY_WEEKLY_KEY]) {
      const legacyRaw = localStorage.getItem(key);
      if (legacyRaw) {
        const parsed = JSON.parse(legacyRaw);
        const normalized = tryNormalizeState(parsed);
        if (normalized) {
          migrated[getAccountKey(normalized)] = normalized;
        }
      }
    }
    if (Object.keys(migrated).length > 0) {
      return { accounts: migrated, isCustom: true };
    }
  } catch {
    // Ignore invalid localStorage payload
  }
  return { accounts: {}, isCustom: false };
}

export default function App() {
  const initial = useMemo(() => loadStoredAccounts(), []);
  const [accountsMap, setAccountsMap] = useState<Record<string, PortfolioState>>(initial.accounts);
  const [isCustomData, setIsCustomData] = useState<boolean>(initial.isCustom);

  const accountKeys = Object.keys(accountsMap);
  const [selectedAccount, setSelectedAccount] = useState<string>(accountKeys[0] ?? '');
  const [activeTab, setActiveTab] = useState<DashboardTab>('overview');
  const [importOpen, setImportOpen] = useState(false);

  const accountsList = useMemo(() => Object.values(accountsMap), [accountsMap]);
  const isCompare = selectedAccount === 'compare' && accountsList.length >= 2 && activeTab === 'overview';
  const activeSingleKey =
    selectedAccount !== 'compare' && accountsMap[selectedAccount]
      ? selectedAccount
      : (accountKeys[0] ?? '');
  const activeSingleState = activeSingleKey ? accountsMap[activeSingleKey] : undefined;

  const handleImportStates = (importedList: PortfolioState[]) => {
    if (!importedList.length) return;
    const base = isCustomData ? { ...accountsMap } : {};
    let lastKey = activeSingleKey;
    for (const rawItem of importedList) {
      const st = normalizePortfolioState(rawItem);
      const k = getAccountKey(st);
      base[k] = st;
      lastKey = k;
    }
    setAccountsMap(base);
    setIsCustomData(true);
    try {
      localStorage.setItem(STORAGE_ACCOUNTS_KEY, JSON.stringify(base));
    } catch {
      // Ignore storage quota overflow for multi-year simulation files; keep imported state in memory
    }
    setSelectedAccount(importedList.length > 1 && activeTab === 'overview' ? 'compare' : lastKey);
  };

  const handleClearAccounts = () => {
    localStorage.removeItem(STORAGE_ACCOUNTS_KEY);
    localStorage.removeItem(LEGACY_DAILY_KEY);
    localStorage.removeItem(LEGACY_WEEKLY_KEY);
    setAccountsMap({});
    setIsCustomData(false);
    setSelectedAccount('');
  };

  const handleSelectTab = (tab: DashboardTab) => {
    setActiveTab(tab);
    if (tab !== 'overview' && selectedAccount === 'compare') {
      setSelectedAccount(accountKeys[0] ?? '');
    }
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900">
      <Header
        activeTab={activeTab}
        onSelectTab={handleSelectTab}
        onOpenImport={() => setImportOpen(true)}
      />

      <main className="max-w-[1440px] mx-auto px-6 py-6 space-y-6">
        <h1 className="sr-only">Breakout Ledger Multi-Strategy Portfolio Dashboard</h1>

        {!activeSingleState ? (
          <section className="bg-white border border-slate-200 rounded-xl p-10 text-center max-w-xl mx-auto mt-10">
            <Upload className="w-7 h-7 text-slate-400 mx-auto" />
            <h2 className="mt-4 font-display text-base font-semibold text-slate-900">
              No strategy accounts loaded
            </h2>
            <p className="mt-1.5 text-xs text-slate-500">
              No bundled sample strategies are loaded. Import one or more{' '}
              <code className="font-mono text-slate-700">portfolio_state.json</code> or{' '}
              <code className="font-mono text-slate-700">test_*.json</code> files exported by the bot to view analytics.
            </p>
            <button
              type="button"
              onClick={() => setImportOpen(true)}
              className="mt-5 px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 transition-colors cursor-pointer"
            >
              Import Bot JSON
            </button>
          </section>
        ) : (
          <>
            {/* Workspace Toolbar: Dynamic Multi-Account Switcher & Clean Unboxed Metadata */}
            <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
              <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-200/70 rounded-lg">
                {accountsList.map((acct) => {
                  const key = getAccountKey(acct);
                  const active = !isCompare && activeSingleKey === key;
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setSelectedAccount(key)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                        active ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {formatAccountLabel(acct)}
                    </button>
                  );
                })}
                {accountsList.length >= 2 && (
                  <button
                    type="button"
                    disabled={activeTab !== 'overview'}
                    onClick={() => setSelectedAccount('compare')}
                    title={activeTab !== 'overview' ? 'Comparison view is available on Overview' : undefined}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                      isCompare ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Compare All ({accountsList.length})
                  </button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono tabular-nums">
                <span>Imported Bot JSON</span>
                <span aria-hidden="true">·</span>
                <span>Session {activeSingleState.metadata.last_processed_date ?? 'N/A'}</span>
                <span aria-hidden="true">·</span>
                <span>{activeSingleState.metadata.execution_timezone}</span>
                <span aria-hidden="true">·</span>
                <span>$100,000 Base</span>
                {isCustomData && (
                  <>
                    <span aria-hidden="true">·</span>
                    <button
                      type="button"
                      onClick={handleClearAccounts}
                      className="font-sans text-slate-700 hover:text-slate-900 underline underline-offset-2 cursor-pointer"
                    >
                      Clear Data
                    </button>
                  </>
                )}
              </div>
            </div>

            {/* Active View */}
            {activeTab === 'overview' && (
              <OverviewTab
                accounts={accountsList}
                activeState={activeSingleState}
                isCompare={isCompare}
              />
            )}

            {activeTab === 'positions' && <PositionsTab key={activeSingleKey} state={activeSingleState} />}

            {activeTab === 'tax' && <TaxLedgerTab key={activeSingleKey} state={activeSingleState} />}

            {activeTab === 'scanner' && <ScannerTelegramTab key={activeSingleKey} state={activeSingleState} />}
          </>
        )}
      </main>

      <ImportModal
        isOpen={importOpen}
        onClose={() => setImportOpen(false)}
        onImportStates={handleImportStates}
        onClearAccounts={handleClearAccounts}
      />
    </div>
  );
}
