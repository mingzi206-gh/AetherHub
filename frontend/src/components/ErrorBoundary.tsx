import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertTriangle, RotateCcw } from 'lucide-react';
import { txGlobal } from '../lib/i18n';

interface Props {
  children: ReactNode;
  onReset?: () => void;
}

interface State {
  error: Error | null;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[AetherHub UI Error]', error, info);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex h-full items-center justify-center p-8">
          <div className="max-w-md rounded-2xl border border-[#E6E8EC] bg-white p-6 text-center shadow-sm">
            <div className="mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-xl bg-rose-50 text-rose-600">
              <AlertTriangle className="h-5 w-5" />
            </div>
            <h2 className="text-[15px] font-semibold text-[#111113]">
              {txGlobal('Page Render Error', '当前页面渲染异常')}
            </h2>
            <p className="mt-1.5 break-all font-mono text-[12px] text-[#646873]">
              {this.state.error.message || txGlobal('Unknown UI error', '未知界面错误')}
            </p>
            <button
              type="button"
              onClick={() => {
                this.setState({ error: null });
                this.props.onReset?.();
              }}
              className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white hover:bg-neutral-800"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              {txGlobal('Back to Services', '返回服务台')}
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
